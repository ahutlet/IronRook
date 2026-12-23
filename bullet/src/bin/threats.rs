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
//! lr, final_lr, wdl, schedule, out, save_rate, threads, seed, ft8, resume, start,
//! init: start from a checkpoint's exported weights when its optimiser state is gone),
//! plus x (threats,pairs,hm: which extra input sets), kb (16), l1 (16), heads (plain
//! or dual: see the model below; engine flag V5_DUAL), int_heads (1: train for the
//! engine's integer dual heads, export with --int-heads), mat (1: a material
//! output beside the layers, engine flag V5_MAT: every piece-square input has a
//! value per output bucket, without king buckets, that goes straight to the
//! score; it starts from plain piece values), direct (1: a direct output, plain
//! heads, engine flag V5_DIRECT: every L1 output, unclipped, also goes straight
//! to the score with a weight per output bucket), bands (1: the king buckets
//! once per band of the opponent's non-pawn material, engine flag V5_BANDS),
//! map_threads (8),
//! debug (print the first n mapped samples) and read_test (seconds: only measure
//! how fast the disk and CPU deliver positions, then stop).
//!
//! Which positions train (all off by default): filter=1 turns on the set
//! below, each also settable alone: quiet=1 (skip positions in check or
//! whose recorded move is a capture), agree=1 (keep a position with the
//! probability our win/draw/loss model gives its actual result), skip=n (keep
//! 1 in n+1 at random), open=a,b (records with a game ply: skip plies below
//! a, ramp the kept share up to all by ply b), decided=s,k (keep a share k of
//! positions whose |score| is at least s), balance=1 (thin over-represented
//! piece counts toward a target mix; piece counts below balance_min, 0.01,
//! of the positions do not set how much, or the few positions that have them
//! would repeat tens of times).
//!
//! Loss: loss=mse (default: squared error of sigmoids, `wdl` result weight)
//! or loss=wdl: net output and target both as expected scores through our
//! win/draw/loss model (piece-count dependent, src/search.rs `wdl_params`),
//! error to the power pow (2.5), plus asym (0.25) times that when the net is
//! the more optimistic; the target mixes score and result as lambda (score
//! weight) going lambda_start -> lambda_end (0.9 both) with a dip of
//! lambda_dip (0.2) at mid-run.
//!
//! Learning rates per part (Adam: training c * v gives c times the rate on
//! that part): bucket_lr (1.0) for the king-bucket rows, threat_lr (1.0) for
//! the extra inputs' rows. Weight decay: ft_decay and dense_decay (0.01). The last superbatch runs at
//! final_lr: a one-superbatch test needs final_lr=lr, or it learns nothing.
//!
//! Checked 2026-12-07 (256 wide, 50M positions): the engine's evaluation of
//! the exported net follows bullet's `raw` lines within quantisation error,
//! while zeroing the extra rows moves it by 205 cp on average.
//! Saved as f32 (quantised.bin): ft [psq inputs][H] (factoriser folded), ft
//! bias [H], x [x rows][H], l1 [B][L1][H], l1 bias [B][L1], l2 [B][32][L1],
//! l2 bias [B][32], l3 [B][32], l3 bias [B], with mat=1 mat [768][B], with direct=1 direct [B][L1]; `train/from_bullet.py --x ...`
//! turns it into an engine net.
use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{Arc, LazyLock},
};

use bullet_lib::{
    trainer::schedule::lr::{CosineDecayLR, ExponentialDecayLR, LrScheduler},
    value::save::save_to_checkpoint,
};
use bullet_trainer::{
    model::{
        Affine, DenseInput, InitSettings, ModelDefinition, ModelEvaluator, ModelInputs, ModelInputsMapper, ModelNode, ModelWeights,
        SavedFormat, SparseInput,
    },
    optimiser::{
        Optimiser,
        adam::{AdamW, AdamWParams},
    },
    reader::{DataReader, ReadMapLoader},
    run::{DefaultDevice, HostPool, TrainingSchedule, TrainingSteps, train},
};
use bullet_compiler::tensor::TValue;
use ironrook_bullet::{BUFFER, RecordReader, Rng, data_files};
use ironrook::{
    data::{pack, unpack},
    nnue::{BANDS, bucket, inputs_of},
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

/// Where the material output starts (mat=1): centipawns for a pawn, knight, bishop, rook, queen, king.
const MAT_START: [f32; 6] = [100.0, 300.0, 300.0, 500.0, 900.0, 0.0];

/// Samples left to print (IRONROOK_DEBUG=n).
static DEBUG_LEFT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

/// One of our 32-byte records, as read.
#[derive(Clone, Copy, Default)]
struct Rec([u8; 32]);

type InputTy = ((((((SparseInput, SparseInput), SparseInput), SparseInput), SparseInput), DenseInput<f32>), DenseInput<f32>);

/// Training options read once at startup (see the module comment).
#[derive(Clone, Copy)]
struct Opts {
    wdl_loss: bool,
    lambda_start: f32,
    lambda_end: f32,
    lambda_dip: f32,
    quiet: bool,
    agree: bool,
    skip: u64,
    open: (u32, u32),
    decided: (i32, f64),
    balance: bool,
    balance_min: f64,
}
static OPTS: std::sync::OnceLock<Opts> = std::sync::OnceLock::new();

/// A uniform number in [0, 1) from `r`, one of several independent draws (`salt`).
fn uni(r: u64, salt: u64) -> f64 {
    let mut z = r ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Our expected score (win + draw / 2) for a score of the side to move, by piece count.
fn expected(score: f64, pieces: u32) -> f64 {
    let (a, b) = ironrook::search::wdl_params(pieces);
    let w = 1.0 / (1.0 + ((a - score) / b).exp());
    let l = 1.0 / (1.0 + ((a + score) / b).exp());
    (1.0 + w - l) / 2.0
}

/// The share of positions to keep at each piece count (2..=32), relative:
/// fewer in the opening and the barest endings, most in the middlegame.
fn balance_target(pc: usize) -> f64 {
    match pc {
        0..=13 => 0.3 + 0.7 * (pc.saturating_sub(2) as f64 / 11.0),
        14..=26 => 1.0,
        _ => 1.0 - 0.3 * ((pc - 26) as f64 / 6.0),
    }
}

thread_local! {
    /// Piece-count balancing: positions seen per count, and the keep share per count.
    static BALANCE: RefCell<([u64; 33], [f64; 33], u64)> = const { RefCell::new(([0; 33], [1.0; 33], 0)) };
}

/// The record filter (`RecordReader::keep`): which positions train.
fn keep(rec: &[u8], r: u64) -> bool {
    let o = OPTS.get().expect("options");
    if o.skip > 0 && uni(r, 1) * (o.skip + 1) as f64 >= 1.0 {
        return false;
    }
    let ply1 = rec[29] as u32;
    if ply1 > 0 {
        let ply = ply1 - 1;
        if ply < o.open.0 {
            return false;
        }
        if ply < o.open.1 && uni(r, 2) >= 0.1 + 0.9 * (ply - o.open.0) as f64 / (o.open.1 - o.open.0).max(1) as f64 {
            return false;
        }
    }
    let rd = unpack(rec);
    let score = rd.score as i32;
    if o.decided.0 > 0 && score.abs() >= o.decided.0 && uni(r, 3) >= o.decided.1 {
        return false;
    }
    let pieces = rd.occ.count_ones();
    // Search-tree samples (datagen tree=N) have no game result to agree with.
    if o.agree && rec[29] != ironrook::data::TREE_SAMPLE {
        // The chance our model gives the game's actual result (white's view).
        static PARAMS: LazyLock<[(f64, f64); 65]> = LazyLock::new(|| std::array::from_fn(|n| ironrook::search::wdl_params(n as u32)));
        let (a, b) = PARAMS[pieces as usize];
        let win = |s: f64| 1.0 / (1.0 + ((a - s) / b).exp());
        let p = match rd.result {
            2 => win(score as f64),
            0 => win(-score as f64),
            _ => 1.0 - win(score as f64) - win(-score as f64),
        };
        if uni(r, 4) >= p {
            return false;
        }
    }
    if o.quiet && (rd.best.is_capture() || rd.in_check()) {
        return false;
    }
    if o.balance {
        let pc = (pieces as usize).min(32);
        let k = BALANCE.with(|b| {
            let (seen, share, n) = &mut *b.borrow_mut();
            seen[pc] += 1;
            *n += 1;
            if n.is_multiple_of(4096) {
                // Keep share per count: target / observed, at 1 for the scarcest count
                // that has at least balance_min of the positions (and for rarer ones).
                let total = *n as f64;
                let tsum: f64 = (2..=32).map(balance_target).sum();
                let ratio = |c: usize| (balance_target(c) / tsum) / (seen[c] as f64 / total);
                let best = (2..=32).filter(|&c| seen[c] as f64 / total > o.balance_min).map(ratio).fold(0.0, f64::max);
                for c in 2..=32 {
                    share[c] = if seen[c] == 0 || best == 0.0 { 1.0 } else { (ratio(c) / best).clamp(0.025, 1.0) };
                }
            }
            share[pc]
        });
        if uni(r, 5) >= k {
            return false;
        }
    }
    true
}

/// `read_test=<seconds>`: how fast this machine's disk and CPU deliver
/// training positions, with the run's own files, filters, `threads` and
/// IRONROOK_BLOCK; no GPU used. Run it before paying for a long run: a rate
/// below the GPU's means the GPU will wait for data.
#[allow(clippy::too_many_arguments)]
fn read_test(files: &[std::path::PathBuf], seed: u64, threads: usize, filtering: bool, layout: &[u8; 64], per_band: usize, x: &Layout, secs: f64) {
    use std::{io::Read, time::Instant};
    let bytes: u64 = files.iter().map(|f| std::fs::metadata(f).expect("data file").len()).sum();
    // One thread over the first records: the share the filters keep, and the
    // cost of building the net's inputs (what the map_threads do).
    let mut head = Vec::new();
    std::fs::File::open(&files[0]).expect("data file").take(32 << 20).read_to_end(&mut head).expect("read data");
    let recs = head.as_chunks::<32>().0;
    let mut rng = Rng(seed);
    let kept: Vec<_> = recs.iter().filter(|r| !filtering || keep(&r[..], rng.next())).collect();
    let share = kept.len() as f64 / recs.len() as f64;
    let (mut psq, mut rows) = ([0i32; MAX_PSQ], [0i32; MAX_X]);
    let t0 = Instant::now();
    for r in &kept {
        let pos = unpack(&r[..]).position();
        for persp in 0..2 {
            fill(&pos, layout, per_band, x, persp, &mut psq, &mut rows);
            std::hint::black_box((&psq, &rows));
        }
    }
    let inputs = kept.len() as f64 / t0.elapsed().as_secs_f64();
    // Whole buffers only: a buffer is read in full before any of it is handed out.
    let reader = RecordReader { files: Arc::new(files.to_vec()), seed, threads, convert: |r| Rec(r.try_into().unwrap()), keep: if filtering { Some(keep) } else { None } };
    // (Timed here, not after the call: the reader finishes one more buffer before it ends.)
    let (t0, mut n, mut took) = (Instant::now(), 0usize, 0.0);
    reader.read_chunks(0, |chunk: &[Rec]| {
        n += chunk.len();
        took = t0.elapsed().as_secs_f64();
        n.is_multiple_of(BUFFER) && took >= secs
    });
    let rate = n as f64 / took;
    println!(
        "read test: {:.0}k positions/s with {threads} threads, {:.0}% of the records read are kept, so {:.0} MB/s from {:.1} GB of files (what fits in memory is read from the disk only once); inputs: {:.0}k positions/s per thread",
        rate / 1e3, share * 100.0, rate / share * 32.0 / 1e6, bytes as f64 / 1e9, inputs / 1e3
    );
}

thread_local! {
    static BUF: RefCell<(Vec<u32>, Vec<u16>)> = RefCell::new((Vec::with_capacity(64), Vec::with_capacity(512)));
}

/// `persp`'s inputs for `pos` into bullet's lists (-1 ends a short list).
fn fill(pos: &Position, layout: &[u8; 64], per_band: usize, x: &Layout, persp: usize, psq_out: &mut [i32], x_out: &mut [i32]) {
    BUF.with(|b| {
        let (psq, rows) = &mut *b.borrow_mut();
        psq.clear();
        rows.clear();
        inputs_of(pos, layout, true, per_band, x, persp, psq, rows);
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

fn mapper(inputs: &ModelInputs<InputTy>, x: Layout, wdl: f32, layout: [u8; 64], per_band: usize) -> ModelInputsMapper<Rec> {
    ModelInputsMapper::build(inputs, move |rec: &Rec, step, ((((((stm_psq, ntm_psq), stm_x), ntm_x), out_bucket), target), curve)| {
        let r = unpack(&rec.0);
        let pos = r.position();
        let stm = pos.stm;
        fill(&pos, &layout, per_band, &x, stm, stm_psq, stm_x);
        fill(&pos, &layout, per_band, &x, stm ^ 1, ntm_psq, ntm_x);
        out_bucket[0] = bucket(pos.occ().count_ones(), OUTPUT_BUCKETS) as i32;
        // Records hold white's score and result (0, 1, 2): the side to move's here.
        let (score, result) = if stm == WHITE {
            (f32::from(r.score), f32::from(r.result) / 2.0)
        } else {
            (-f32::from(r.score), 1.0 - f32::from(r.result) / 2.0)
        };
        let pieces = pos.occ().count_ones();
        let o = OPTS.get().expect("options");
        target[0] = if r.ply1 == ironrook::data::TREE_SAMPLE {
            // A search-tree sample: no game result, the score alone.
            if o.wdl_loss { expected(f64::from(score), pieces) as f32 } else { 1.0 / (1.0 + (-score / 400.0).exp()) }
        } else if o.wdl_loss {
            // Expected score from our model; score weight lambda on a schedule with a mid-run dip.
            let done = step.total_batches() as f32 / (step.final_superbatch() * step.batches_per_superbatch()) as f32;
            let t = done.clamp(0.0, 1.0);
            let lambda = (o.lambda_start + (o.lambda_end - o.lambda_start) * t - o.lambda_dip * (std::f32::consts::PI * t).sin()).clamp(0.0, 1.0);
            lambda * expected(f64::from(score), pieces) as f32 + (1.0 - lambda) * result
        } else {
            wdl * result + (1.0 - wdl) / (1.0 + (-score / 400.0).exp())
        };
        // The net's output (x 400 = our score units) through the same model: slope and offset.
        let (a, b) = ironrook::search::wdl_params(pieces);
        curve[0] = (400.0 / b) as f32;
        curve[1] = (a / b) as f32;
        if DEBUG_LEFT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) > 0 {
            let n = |v: &[i32]| v.iter().take_while(|&&f| f >= 0).count();
            println!(
                "debug {} | score {score} result {result} target {:.4} bucket {} | psq {} {} x {} {} | stm psq {:?}",
                pos.to_fen(), target[0], out_bucket[0], n(stm_psq), n(ntm_psq), n(stm_x), n(ntm_x), &stm_psq[..n(stm_psq)]
            );
        }
    })
}

/// `init=<checkpoint dir>`: start from a checkpoint's exported weights (its
/// quantised.bin, written in the `saved_format` order of `main`) with fresh
/// optimiser state, for a checkpoint whose optimiser state is gone. Undoes each
/// export transform: the folded piece-square rows are split back into the
/// per-bucket part and the shared factoriser, each within the +-0.99 both are
/// trained within (always possible for a net trained here: they were once
/// split that way), the extra-input rows are divided by `threat_lr`, and the
/// transposed layers are transposed back.
fn init_from_export(weights: &mut ModelWeights, dir: &str, hidden: usize, kb: usize, bucket_lr: f32, threat_lr: f32, mat: bool, direct: bool) {
    let bytes = std::fs::read(format!("{dir}/quantised.bin")).expect("init: quantised.bin");
    let floats: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let mut off = 0;
    let mut take = |id: &str, w: &ModelWeights| {
        let n = w.get(id).values.size();
        assert!(off + n <= floats.len(), "init: {dir} is too short for {id} (wrong shape?)");
        let v = floats[off..off + n].to_vec();
        off += n;
        v
    };
    let set = |w: &mut ModelWeights, id: &str, v: Vec<f32>| assert!(w.set(id, TValue::F32(v)), "init: size mismatch for {id}");
    let untranspose = |w: &ModelWeights, id: &str, v: &[f32]| {
        // SavedFormat::transpose wrote new[cols * i + j] = old[rows * j + i].
        let (rows, cols) = (w.get(id).shape.rows(), w.get(id).shape.cols());
        let mut old = vec![0.0; v.len()];
        for i in 0..rows {
            for j in 0..cols {
                old[rows * j + i] = v[cols * i + j];
            }
        }
        old
    };

    // Piece-square rows: column c = bucket * 768 + feature, element (r, c) at c * hidden + r;
    // the factoriser (hidden x 768) is repeated over the buckets.
    let folded = take("l0w", weights);
    assert_eq!(folded.len(), hidden * 768 * kb);
    let (mut per_bucket, mut shared) = (vec![0.0f32; folded.len()], vec![0.0f32; hidden * 768]);
    let mut infeasible = 0usize;
    for f in 0..768 {
        for r in 0..hidden {
            let at = |b: usize| (b * 768 + f) * hidden + r;
            let (lo, hi) = (0..kb).fold((f32::MAX, f32::MIN), |(lo, hi), b| (lo.min(folded[at(b)]), hi.max(folded[at(b)])));
            let (from, to) = ((hi - 0.99).max(-0.99), (lo + 0.99).min(0.99));
            let s = if from <= to {
                ((lo + hi) / 2.0).clamp(from, to)
            } else {
                infeasible += 1;
                ((lo + hi) / 2.0).clamp(-0.99, 0.99)
            };
            shared[f * hidden + r] = s;
            for b in 0..kb {
                per_bucket[at(b)] = (folded[at(b)] - s) / bucket_lr;
            }
        }
    }
    set(weights, "l0w", per_bucket);
    set(weights, "l0f", shared);
    let v = take("l0xb", weights);
    set(weights, "l0xb", v);
    let v = take("l0xw", weights).into_iter().map(|w| w / threat_lr).collect();
    set(weights, "l0xw", v);
    for id in ["l1w", "l1b", "l2w", "l2b", "l3w", "l3b"] {
        let v = take(id, weights);
        let v = if id.ends_with('w') { untranspose(weights, id, &v) } else { v };
        set(weights, id, v);
    }
    if mat {
        let v = take("matw", weights);
        set(weights, "matw", v);
    }
    if direct {
        let v = take("dirw", weights);
        set(weights, "dirw", untranspose(weights, "dirw", &v));
    }
    // The file is padded to a multiple of 64 bytes.
    assert!(floats.len() - off < 16, "init: {} floats left over in {dir} (wrong shape?)", floats.len() - off);
    println!("init from {dir}: {off} weights, {infeasible} piece-square weights clipped by the split");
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
    let dual = get("heads", "plain") == "dual";
    let int_heads = get("int_heads", "0") == "1";
    let mat = get("mat", "0") == "1";
    let direct = get("direct", "0") == "1";
    assert!(!(direct && dual), "direct=1 needs heads=plain (dual heads have their own)");
    assert!(!int_heads || dual, "int_heads=1 needs heads=dual");
    assert!(kb == 16 || kb == 32, "kb must be 16 or 32");
    assert!(l1_size == 16 || l1_size == 32, "l1 must be 16 or 32");
    let layout = layout64(kb);
    // bands=1: the king buckets once per band of the opponent's material.
    let bands = get("bands", "0") == "1";
    assert!(!(bands && (mat || kb != 16)), "bands=1 needs kb=16 and no material output");
    let (per_band, kb) = if bands { (kb, kb * BANDS) } else { (0, kb) };
    let psq_inputs = 768 * kb;
    // Which positions train, and the loss (module comment); filter=1 sets every filter's default.
    let all = get("filter", "0") == "1";
    let flag = |k: &str| get(k, if all { "1" } else { "0" }) == "1";
    let pair = |k: &str, d: &str| -> (f64, f64) {
        let v = get(k, d);
        let (a, b) = v.split_once(',').unwrap_or_else(|| panic!("{k}=a,b"));
        (a.parse().unwrap(), b.parse().unwrap())
    };
    let open = pair("open", if all { "12,28" } else { "0,0" });
    let decided = pair("decided", if all { "1200,0.25" } else { "0,1" });
    let opts = Opts {
        wdl_loss: get("loss", "mse") == "wdl",
        lambda_start: get("lambda_start", "0.9").parse().unwrap(),
        lambda_end: get("lambda_end", "0.9").parse().unwrap(),
        lambda_dip: get("lambda_dip", "0.2").parse().unwrap(),
        quiet: flag("quiet"),
        agree: flag("agree"),
        skip: get("skip", if all { "2" } else { "0" }).parse().unwrap(),
        open: (open.0 as u32, open.1 as u32),
        decided: (decided.0 as i32, decided.1),
        balance: flag("balance"),
        balance_min: get("balance_min", "0.01").parse().unwrap(),
    };
    OPTS.set(opts).ok();
    let filtering = opts.skip > 0 || opts.quiet || opts.agree || opts.open.1 > 0 || opts.decided.0 > 0 || opts.balance;
    let pow: f32 = get("pow", "2.5").parse().unwrap();
    let asym: f32 = get("asym", "0.25").parse().unwrap();
    let bucket_lr: f32 = get("bucket_lr", "1.0").parse().unwrap();
    let threat_lr: f32 = get("threat_lr", "1.0").parse().unwrap();
    let ft_decay: f32 = get("ft_decay", "0.01").parse().unwrap();
    let dense_decay: f32 = get("dense_decay", "0.01").parse().unwrap();
    println!(
        "loss {} (pow {pow}, asym {asym}, lambda {}->{} dip {}), filters: quiet {} agree {} skip {} open {:?} decided {:?} balance {} (min {}); lr x{bucket_lr} buckets, x{threat_lr} threats; decay ft {ft_decay} dense {dense_decay}",
        if opts.wdl_loss { "wdl" } else { "mse" }, opts.lambda_start, opts.lambda_end, opts.lambda_dip, opts.quiet, opts.agree, opts.skip, opts.open, opts.decided, opts.balance, opts.balance_min
    );
    let x = Layout::new(sets.contains("threats"), sets.contains("pairs"), sets.contains("hm"));
    let resume = args.get("resume").cloned();
    DEBUG_LEFT.store(get("debug", "0").parse().unwrap(), std::sync::atomic::Ordering::Relaxed);
    let files = data_files(&get("data", "data/g1"));
    println!("hidden {hidden}, king buckets {kb} (material bands {bands}), l1 {l1_size}, heads {}, material output {mat}, direct output {direct}, extra inputs {sets} ({} rows), ft8 {ft8}, resume {resume:?}, data: {} files", if dual { "dual" } else { "plain" }, x.rows, files.len());

    if let Some(secs) = args.get("read_test") {
        read_test(&files, seed, threads, filtering, &layout, per_band, &x, secs.parse().expect("read_test=<seconds>"));
        return;
    }

    let inputs = ModelInputs::default()
        .add_sparse("stm/psq", (psq_inputs, 1), MAX_PSQ)
        .add_sparse("ntm/psq", (psq_inputs, 1), MAX_PSQ)
        .add_sparse("stm/x", (x.rows, 1), MAX_X)
        .add_sparse("ntm/x", (x.rows, 1), MAX_X)
        .add_sparse("buckets", (OUTPUT_BUCKETS, 1), 1)
        .add_dense("targets", (1, 1))
        .add_dense("curve", (2, 1));

    let defn = ModelDefinition::build(&inputs, |builder, ((((((stm_psq, ntm_psq), stm_x), ntm_x), out_bucket), target), curve)| {
        let l0f = builder.new_weights("l0f", (hidden, 768), InitSettings::Zeroed);
        // Trained as v with weight bucket_lr * v: Adam then moves these rows bucket_lr times as fast.
        let psq_init = InitSettings::Normal { mean: 0.0, stdev: (2.0f32 / 32.0).sqrt() / bucket_lr };
        let mut l0w = builder.new_weights("l0w", (hidden, psq_inputs), psq_init);
        if bucket_lr != 1.0 {
            l0w = l0w * bucket_lr;
        }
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

        // heads=dual: each hidden layer feeds on both squared and plain clipped
        // copies of the layer before (2N, then 2N + 64 inputs to the output, which
        // reads both layers), and the last L1 output, unclipped, adds to the score.
        let (l2_in, l3_in) = if dual { (2 * l1_size, 2 * l1_size + 2 * L2) } else { (l1_size, L2) };
        let l1 = builder.new_affine("l1", hidden, OUTPUT_BUCKETS * l1_size);
        let l2 = builder.new_affine("l2", l2_in, OUTPUT_BUCKETS * L2);
        let l3 = builder.new_affine("l3", l3_in, OUTPUT_BUCKETS);

        // The extra rows scaled after the sparse product (threat_lr: as bucket_lr above).
        let ft = |psq, xin, start, end| {
            let xpart = if threat_lr == 1.0 {
                l0x.slice(start, end).forward(xin)
            } else {
                l0x.weights.slice_rows(start, end).matmul(xin) * threat_lr + l0x.bias.slice_rows(start, end)
            };
            (xpart + l0w.slice_rows(start, end).matmul(psq)).crelu()
        };
        let stm_hidden = ft(stm_psq, stm_x, 0, hidden / 2) * ft(stm_psq, stm_x, hidden / 2, hidden);
        let ntm_hidden = ft(ntm_psq, ntm_x, 0, hidden / 2) * ft(ntm_psq, ntm_x, hidden / 2, hidden);

        let hl1 = stm_hidden.concat(ntm_hidden);
        let z1 = l1.forward(hl1).select(out_bucket);
        let output = if dual {
            // int_heads: round as the engine's integer heads do (activations to
            // 1/128 by truncation, L2 weights to 1/64, output weights to 1/1024;
            // gradients pass straight through), so the net learns to live with it.
            fn act<'a>(v: ModelNode<'a>, int_heads: bool) -> ModelNode<'a> {
                if int_heads { v.faux_quantise(128.0, false) } else { v }
            }
            let (l2, l3) = if int_heads {
                (Affine { weights: l2.weights.faux_quantise(64.0, true), bias: l2.bias }, Affine { weights: l3.weights.faux_quantise(1024.0, true), bias: l3.bias })
            } else {
                (l2, l3)
            };
            let h1 = act(z1.screlu(), int_heads).concat(act(z1.crelu(), int_heads));
            let z2 = l2.forward(h1).select(out_bucket);
            let h2 = act(z2.screlu(), int_heads).concat(act(z2.crelu(), int_heads));
            l3.forward(h1.concat(h2)).select(out_bucket) + z1.slice_rows(l1_size - 1, l1_size)
        } else {
            let hl2 = z1.screlu();
            let hl3 = l2.forward(hl2).select(out_bucket).screlu();
            l3.forward(hl3).select(out_bucket)
        };
        let output = if direct {
            output + builder.new_weights("dirw", (OUTPUT_BUCKETS, l1_size), InitSettings::Zeroed).matmul(z1).select(out_bucket)
        } else {
            output
        };
        let output = if mat {
            // Own view less the other side's, nothing clipped: material keeps counting where the layers level off.
            let w = builder.new_weights("matw", (OUTPUT_BUCKETS, 768), InitSettings::Zeroed).repeat(kb);
            output + (w.matmul(stm_psq).select(out_bucket) - w.matmul(ntm_psq).select(out_bucket)) * 0.5
        } else {
            output
        };
        let loss = if opts.wdl_loss {
            // Expected score through our model: (1 + sig(z - a/b) - sig(-z - a/b)) / 2, z = 400 out / b.
            let z = output * curve.slice_rows(0, 1);
            let k0 = curve.slice_rows(1, 2);
            let e = ((z - k0).sigmoid() - ((-z) - k0).sigmoid() + 1.0) * 0.5;
            let d = e - target;
            d.abs_pow(pow) + d.relu().abs_pow(pow) * asym
        } else {
            output.sigmoid().squared_error(target)
        };
        (Some(loss.reduce_sum_batch()), vec![("output".to_string(), output)])
    });

    let mut weights = ModelWeights::new(&defn, seed);
    if mat {
        // Input f = (0: own, 384: theirs) + piece type * 64 + square; score units are 400 cp.
        let v = (0..768).flat_map(|f| [MAT_START[f % 384 / 64] / if f < 384 { 400.0 } else { -400.0 }; OUTPUT_BUCKETS]).collect();
        assert!(weights.set("matw", TValue::F32(v)), "material output: size mismatch");
    }
    if let Some(dir) = args.get("init") {
        init_from_export(&mut weights, dir, hidden, kb, bucket_lr, threat_lr, mat, direct);
    }
    let device = DefaultDevice::new(0).unwrap();
    let mut evaluator = ModelEvaluator::new(&defn, device.clone()).unwrap();
    let mut optimiser = Optimiser::<_, AdamW<_>>::new(defn, weights, device.clone(), AdamWParams::default()).unwrap();

    // 16-bit piece-square weights: folded within +-1.98 (0.99 each for bucket
    // and factoriser); 8-bit extra-input rows within +-127/255; l1 within
    // +-1.98 (the default: 8 bits in the engine); the rest is f32 there.
    // (Bounds of the scaled parts in their own units: the weight is lr x v.)
    let half = AdamWParams { max_weight: 0.99, min_weight: -0.99, decay: ft_decay, ..Default::default() };
    optimiser.set_params_for_weight("l0w", AdamWParams { max_weight: 0.99 / bucket_lr, min_weight: -0.99 / bucket_lr, ..half });
    optimiser.set_params_for_weight("l0f", half);
    let x8 = AdamWParams { max_weight: FT8_MAX / threat_lr, min_weight: -FT8_MAX / threat_lr, decay: ft_decay, ..Default::default() };
    optimiser.set_params_for_weight("l0xw", x8);
    optimiser.set_params_for_weight("l1w", AdamWParams { decay: dense_decay, ..Default::default() });
    let free = AdamWParams { max_weight: 1e4, min_weight: -1e4, decay: dense_decay, ..Default::default() };
    for w in ["l1b", "l2w", "l2b", "l3w", "l3b"] {
        optimiser.set_params_for_weight(w, free);
    }
    if mat {
        // No decay: far from a level score the loss hardly holds these values up against it.
        optimiser.set_params_for_weight("matw", AdamWParams { decay: 0.0, ..free });
    }
    if direct {
        optimiser.set_params_for_weight("dirw", free);
    }
    if int_heads {
        // What the engine's 8-bit L2 (x64) and 16-bit output (x1024) weights hold.
        optimiser.set_params_for_weight("l2w", AdamWParams { max_weight: 127.0 / 64.0, min_weight: -127.0 / 64.0, decay: dense_decay, ..Default::default() });
        optimiser.set_params_for_weight("l3w", AdamWParams { max_weight: 31.9, min_weight: -31.9, decay: dense_decay, ..Default::default() });
    }
    if let Some(dir) = &resume {
        optimiser.load_from_checkpoint(&format!("{dir}/optimiser_state")).unwrap();
        println!("resumed from {dir}");
    }

    let mut saved_format = vec![
        SavedFormat::id("l0w").transform(move |store, weights| {
            let factoriser = store.get("l0f").values.f32().repeat(kb);
            let lim = if ft8 { FT8_MAX } else { f32::MAX };
            weights.into_iter().zip(factoriser).map(|(a, b)| (a * bucket_lr + b).clamp(-lim, lim)).collect()
        }),
        SavedFormat::id("l0xb"),
        SavedFormat::id("l0xw").transform(move |_, weights| weights.into_iter().map(|w| w * threat_lr).collect()),
        SavedFormat::id("l1w").transpose(),
        SavedFormat::id("l1b"),
        SavedFormat::id("l2w").transpose(),
        SavedFormat::id("l2b"),
        SavedFormat::id("l3w").transpose(),
        SavedFormat::id("l3b"),
    ];
    if mat {
        saved_format.push(SavedFormat::id("matw"));
    }
    if direct {
        saved_format.push(SavedFormat::id("dirw").transpose());
    }

    let reader = RecordReader { files: Arc::new(files), seed, threads, convert: |r| Rec(r.try_into().unwrap()), keep: if filtering { Some(keep) } else { None } };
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
        ReadMapLoader::new(reader, mapper(&inputs, x, wdl, layout, per_band), map_threads),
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
    let eval_mapper = mapper(&inputs, x, 0.0, layout, per_band);
    let pool = HostPool::new(device.clone());
    for fen in ironrook::bench::POSITIONS {
        let pos = Position::from_fen(fen).unwrap();
        let rec = Rec(pack(&pos, 0, ironrook::types::Move::NULL));
        let batch = eval_mapper.map(&pool, &[rec], Default::default(), 1).unwrap().to_device(&device).unwrap();
        let output = evaluator.evaluate(&batch).unwrap().get("output").unwrap();
        println!("raw {fen} {:.6}", output.to_host().unwrap().f32()[0]);
    }
}
