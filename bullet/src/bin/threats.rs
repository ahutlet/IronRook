//! Trains an IronRook net with extra inputs (threats, pawn pairs, fifty-move
//! buckets: engine net version 5, flag bits 1-3) with bullet's model API.
//! Every input comes from the engine's own code (`ironrook::nnue::inputs_of`
//! on the record's position), so trainer and engine cannot disagree on them.
//!
//! Net: 16 (kb=16) or 32 (kb=32) mirrored king buckets x 768 piece-square
//! inputs (+ a shared factoriser) and the extra inputs' rows, summed into one
//! H-wide feature layer (the engine's combined accumulator), CReLU, pairwise
//! products (H/2 per side) -> L1 (l1=16 or 32) -> 32 -> 1 with SCReLU, 8
//! material output buckets; loss =
//! (sigmoid(out) - target)^2, target = (1 - wdl) * sigmoid(score / 400) + wdl
//! * result, as src/main.rs.
//!
//!   cargo run --release --features metal --bin threats -- data=data/g1 hidden=1024 superbatches=100 out=runs/T1
//!
//! Options (key=value) as src/main.rs (data, hidden, superbatches, batches,
//! lr, final_lr, wdl, schedule, out, save_rate, threads, seed, ft8, resume, start),
//! plus x (threats,pairs,hm: which extra input sets), kb (16), l1 (16), map_threads (8) and
//! debug (print the first n mapped samples). The last superbatch runs at
//! final_lr: a one-superbatch test needs final_lr=lr, or it learns nothing.
//!
//! Checked 2026-12-07 (256 wide, 50M positions): the engine's evaluation of
//! the exported net follows bullet's `raw` lines within quantisation error,
//! while zeroing the extra rows moves it by 205 cp on average.
//! Saved as f32 (quantised.bin): ft [psq inputs][H] (factoriser folded), ft
//! bias [H], x [x rows][H], l1 [B][L1][H], l1 bias [B][L1], l2 [B][32][L1],
//! l2 bias [B][32], l3 [B][32], l3 bias [B]; `train/from_bullet.py --x ...`
//! turns it into an engine net.
use std::{cell::RefCell, collections::HashMap, sync::Arc};

use bullet_lib::{
    trainer::schedule::lr::{CosineDecayLR, ExponentialDecayLR, LrScheduler},
    value::save::save_to_checkpoint,
};
use bullet_trainer::{
    model::{
        Affine, DenseInput, InitSettings, ModelDefinition, ModelEvaluator, ModelInputs, ModelInputsMapper, ModelWeights,
        SavedFormat, SparseInput,
    },
    optimiser::{
        Optimiser,
        adam::{AdamW, AdamWParams},
    },
    reader::ReadMapLoader,
    run::{DefaultDevice, HostPool, TrainingSchedule, TrainingSteps, train},
};
use ironrook_bullet::{RecordReader, data_files};
use ironrook::{
    data::{pack, unpack},
    nnue::{bucket, inputs_of},
    position::Position,
    threats::Layout,
    types::*,
};

const OUTPUT_BUCKETS: usize = 8;
const L2: usize = 32;
/// Our kb16 layout (train/ironrook.py `_kb16`), by rank, files a-d (mirrored).
#[rustfmt::skip]
const BUCKET_LAYOUT_16: [u8; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  8,  9,  9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];
const MAX_PSQ: usize = 32;
/// Active extra inputs per side: at most 8 attacks per non-king piece
/// (240), pawn pairs and one fifty-move bucket stay well below this in
/// legal positions; more stops the run rather than train on a cut list.
const MAX_X: usize = 384;
/// The largest folded feature weight an 8-bit row can hold (127 at QA = 255).
const FT8_MAX: f32 = 127.0 / 255.0;

/// The king layout over all 64 squares, as net headers store it: kb16, or
/// with 32 buckets every square of the mirrored half its own.
fn layout64(kb: usize) -> [u8; 64] {
    std::array::from_fn(|sq| {
        let (r, f) = (sq / 8, sq % 8);
        let i = r * 4 + if f < 4 { f } else { 7 - f };
        if kb == 32 { i as u8 } else { BUCKET_LAYOUT_16[i] }
    })
}

/// Samples left to print (IRONROOK_DEBUG=n).
static DEBUG_LEFT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

/// One of our 32-byte records, as read.
#[derive(Clone, Copy, Default)]
struct Rec([u8; 32]);

type InputTy = (((((SparseInput, SparseInput), SparseInput), SparseInput), SparseInput), DenseInput<f32>);

thread_local! {
    static BUF: RefCell<(Vec<u32>, Vec<u16>)> = RefCell::new((Vec::with_capacity(64), Vec::with_capacity(512)));
}

/// `persp`'s inputs for `pos` into bullet's lists (-1 ends a short list).
fn fill(pos: &Position, layout: &[u8; 64], x: &Layout, persp: usize, psq_out: &mut [i32], x_out: &mut [i32]) {
    BUF.with(|b| {
        let (psq, rows) = &mut *b.borrow_mut();
        psq.clear();
        rows.clear();
        inputs_of(pos, layout, true, x, persp, psq, rows);
        assert!(psq.len() <= MAX_PSQ && rows.len() <= MAX_X, "{} piece-square and {} extra inputs: {}", psq.len(), rows.len(), pos.to_fen());
        for (o, &f) in psq_out.iter_mut().zip(psq.iter()) {
            *o = f as i32;
        }
        if psq.len() < MAX_PSQ {
            psq_out[psq.len()] = -1;
        }
        for (o, &r) in x_out.iter_mut().zip(rows.iter()) {
            *o = i32::from(r);
        }
        if rows.len() < MAX_X {
            x_out[rows.len()] = -1;
        }
    });
}

fn mapper(inputs: &ModelInputs<InputTy>, x: Layout, wdl: f32, layout: [u8; 64]) -> ModelInputsMapper<Rec> {
    ModelInputsMapper::build(inputs, move |rec: &Rec, _step, (((((stm_psq, ntm_psq), stm_x), ntm_x), out_bucket), target)| {
        let r = unpack(&rec.0);
        let pos = r.position();
        let stm = pos.stm;
        fill(&pos, &layout, &x, stm, stm_psq, stm_x);
        fill(&pos, &layout, &x, stm ^ 1, ntm_psq, ntm_x);
        out_bucket[0] = bucket(pos.occ().count_ones(), OUTPUT_BUCKETS) as i32;
        // Records hold white's score and result (0, 1, 2): the side to move's here.
        let (score, result) = if stm == WHITE {
            (f32::from(r.score), f32::from(r.result) / 2.0)
        } else {
            (-f32::from(r.score), 1.0 - f32::from(r.result) / 2.0)
        };
        target[0] = wdl * result + (1.0 - wdl) / (1.0 + (-score / 400.0).exp());
        if DEBUG_LEFT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) > 0 {
            let n = |v: &[i32]| v.iter().take_while(|&&f| f >= 0).count();
            println!(
                "debug {} | score {score} result {result} target {:.4} bucket {} | psq {} {} x {} {} | stm psq {:?}",
                pos.to_fen(), target[0], out_bucket[0], n(stm_psq), n(ntm_psq), n(stm_x), n(ntm_x), &stm_psq[..n(stm_psq)]
            );
        }
    })
}

fn main() {
    let args: HashMap<String, String> = std::env::args()
        .skip(1)
        .filter_map(|a| a.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect();
    let get = |k: &str, d: &str| args.get(k).cloned().unwrap_or_else(|| d.to_string());
    let hidden: usize = get("hidden", "1024").parse().unwrap();
    let superbatches: usize = get("superbatches", "100").parse().unwrap();
    // First superbatch to run: with resume= from checkpoint N, start=N+1 continues the
    // same learning-rate schedule (and a new seed= avoids redrawing the same samples).
    let start: usize = get("start", "1").parse().unwrap();
    let batches: usize = get("batches", "6104").parse().unwrap();
    let initial_lr: f32 = get("lr", "0.001").parse().unwrap();
    let final_lr: f32 = get("final_lr", "0.00001").parse().unwrap();
    let wdl: f32 = get("wdl", "0.25").parse().unwrap();
    let out = get("out", "runs/threats");
    let save_rate: usize = get("save_rate", "10").parse().unwrap();
    let threads: usize = get("threads", "4").parse().unwrap();
    let map_threads: u8 = get("map_threads", "8").parse().unwrap();
    let seed: u64 = get("seed", "1").parse().unwrap();
    let ft8 = get("ft8", "0") == "1";
    let sets = get("x", "threats,pairs,hm");
    let kb: usize = get("kb", "16").parse().unwrap();
    let l1_size: usize = get("l1", "16").parse().unwrap();
    assert!(kb == 16 || kb == 32, "kb must be 16 or 32");
    assert!(l1_size == 16 || l1_size == 32, "l1 must be 16 or 32");
    let layout = layout64(kb);
    let psq_inputs = 768 * kb;
    let x = Layout::new(sets.contains("threats"), sets.contains("pairs"), sets.contains("hm"));
    let resume = args.get("resume").cloned();
    DEBUG_LEFT.store(get("debug", "0").parse().unwrap(), std::sync::atomic::Ordering::Relaxed);
    let files = data_files(&get("data", "data/g1"));
    println!("hidden {hidden}, king buckets {kb}, l1 {l1_size}, extra inputs {sets} ({} rows), ft8 {ft8}, resume {resume:?}, data: {} files", x.rows, files.len());

    let inputs = ModelInputs::default()
        .add_sparse("stm/psq", (psq_inputs, 1), MAX_PSQ)
        .add_sparse("ntm/psq", (psq_inputs, 1), MAX_PSQ)
        .add_sparse("stm/x", (x.rows, 1), MAX_X)
        .add_sparse("ntm/x", (x.rows, 1), MAX_X)
        .add_sparse("buckets", (OUTPUT_BUCKETS, 1), 1)
        .add_dense("targets", (1, 1));

    let defn = ModelDefinition::build(&inputs, |builder, (((((stm_psq, ntm_psq), stm_x), ntm_x), out_bucket), target)| {
        let l0f = builder.new_weights("l0f", (hidden, 768), InitSettings::Zeroed);
        let psq_init = InitSettings::Normal { mean: 0.0, stdev: (2.0f32 / 32.0).sqrt() };
        let mut l0w = builder.new_weights("l0w", (hidden, psq_inputs), psq_init);
        l0w = l0w + l0f.repeat(kb);
        if ft8 {
            l0w = l0w.clip_pass_through_grad(-FT8_MAX, FT8_MAX);
        }
        // The extra inputs' rows, from zero: the net starts as a piece-square
        // net and learns the extra inputs as corrections (random rows would
        // add noise from ~100 active rows). Its bias is the feature layer's.
        let l0x = Affine {
            weights: builder.new_weights("l0xw", (hidden, x.rows), InitSettings::Zeroed),
            bias: builder.new_weights("l0xb", (hidden, 1), InitSettings::Zeroed),
        };

        let l1 = builder.new_affine("l1", hidden, OUTPUT_BUCKETS * l1_size);
        let l2 = builder.new_affine("l2", l1_size, OUTPUT_BUCKETS * L2);
        let l3 = builder.new_affine("l3", L2, OUTPUT_BUCKETS);

        let ft = |psq, xin, start, end| (l0x.slice(start, end).forward(xin) + l0w.slice_rows(start, end).matmul(psq)).crelu();
        let stm_hidden = ft(stm_psq, stm_x, 0, hidden / 2) * ft(stm_psq, stm_x, hidden / 2, hidden);
        let ntm_hidden = ft(ntm_psq, ntm_x, 0, hidden / 2) * ft(ntm_psq, ntm_x, hidden / 2, hidden);

        let hl1 = stm_hidden.concat(ntm_hidden);
        let hl2 = l1.forward(hl1).select(out_bucket).screlu();
        let hl3 = l2.forward(hl2).select(out_bucket).screlu();
        let output = l3.forward(hl3).select(out_bucket);
        let loss = output.sigmoid().squared_error(target);
        (Some(loss.reduce_sum_batch()), vec![("output".to_string(), output)])
    });

    let weights = ModelWeights::new(&defn, seed);
    let device = DefaultDevice::new(0).unwrap();
    let mut evaluator = ModelEvaluator::new(&defn, device.clone()).unwrap();
    let mut optimiser = Optimiser::<_, AdamW<_>>::new(defn, weights, device.clone(), AdamWParams::default()).unwrap();

    // 16-bit piece-square weights: folded within +-1.98 (0.99 each for bucket
    // and factoriser); 8-bit extra-input rows within +-127/255; l1 within
    // +-1.98 (the default: 8 bits in the engine); the rest is f32 there.
    let half = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    optimiser.set_params_for_weight("l0w", half);
    optimiser.set_params_for_weight("l0f", half);
    let x8 = AdamWParams { max_weight: FT8_MAX, min_weight: -FT8_MAX, ..Default::default() };
    optimiser.set_params_for_weight("l0xw", x8);
    let free = AdamWParams { max_weight: 1e4, min_weight: -1e4, ..Default::default() };
    for w in ["l1b", "l2w", "l2b", "l3w", "l3b"] {
        optimiser.set_params_for_weight(w, free);
    }
    if let Some(dir) = &resume {
        optimiser.load_from_checkpoint(&format!("{dir}/optimiser_state")).unwrap();
        println!("resumed from {dir}");
    }

    let saved_format = vec![
        SavedFormat::id("l0w").transform(move |store, weights| {
            let factoriser = store.get("l0f").values.f32().repeat(kb);
            let lim = if ft8 { FT8_MAX } else { f32::MAX };
            weights.into_iter().zip(factoriser).map(|(a, b)| (a + b).clamp(-lim, lim)).collect()
        }),
        SavedFormat::id("l0xb"),
        SavedFormat::id("l0xw"),
        SavedFormat::id("l1w").transpose(),
        SavedFormat::id("l1b"),
        SavedFormat::id("l2w").transpose(),
        SavedFormat::id("l2b"),
        SavedFormat::id("l3w").transpose(),
        SavedFormat::id("l3b"),
    ];

    let reader = RecordReader { files: Arc::new(files), seed, threads, convert: |r| Rec(r.try_into().unwrap()) };
    let net_id = std::path::Path::new(&out).file_name().unwrap().to_string_lossy().to_string();
    let lr_schedule = if get("schedule", "exp") == "cosine" {
        CosineDecayLR { initial_lr, final_lr, final_superbatch: superbatches }.boxed()
    } else {
        ExponentialDecayLR { initial_lr, final_lr, final_superbatch: superbatches }.boxed()
    };
    train(
        &mut optimiser,
        TrainingSchedule {
            steps: TrainingSteps { batch_size: 16_384, batches_per_superbatch: batches, start_superbatch: start, end_superbatch: superbatches },
            lr_schedule,
            log_rate: 128,
            track_grad_norms: false,
        },
        ReadMapLoader::new(reader, mapper(&inputs, x, wdl, layout), map_threads),
        |_, _, _| {},
        |optimiser, step| {
            let sb = step.superbatch();
            if sb.is_multiple_of(save_rate) || sb == step.final_superbatch() {
                let dir = format!("{out}/{net_id}-{sb}");
                std::fs::create_dir_all(&out).unwrap();
                save_to_checkpoint(optimiser, &saved_format, &dir);
                println!("saved {dir}");
            }
        },
    )
    .unwrap();

    // Raw outputs (x 400 = centipawns) to compare with the engine's evaluation of the exported net.
    evaluator.load_device_weights(optimiser.weights()).unwrap();
    let eval_mapper = mapper(&inputs, x, 0.0, layout);
    let pool = HostPool::new(device.clone());
    for fen in ironrook::bench::POSITIONS {
        let pos = Position::from_fen(fen).unwrap();
        let rec = Rec(pack(&pos, 0, ironrook::types::Move::NULL));
        let batch = eval_mapper.map(&pool, &[rec], Default::default(), 1).unwrap().to_device(&device).unwrap();
        let output = evaluator.evaluate(&batch).unwrap().get("output").unwrap();
        println!("raw {fen} {:.6}", output.to_host().unwrap().f32()[0]);
    }
}
