//! Trains an IronRook layered net (engine net version 4) with the bullet
//! trainer, on our unpacked `.bin` records (data/g1/*.bin), sampled at random.
//!
//! The net and loss are those of train/train.py `--layered --inputs kb16`:
//! 16 mirrored king buckets (+ a shared factoriser) -> H, CReLU, pairwise
//! products (H/2 per side) -> 16 -> 32 -> 1 with SCReLU, 8 material output
//! buckets; loss = (sigmoid(out) - target)^2, target = (1 - wdl) *
//! sigmoid(score / 400) + wdl * result. Weights are saved as f32 in our
//! layout; `train/from_bullet.py` turns a checkpoint into an engine net.
//!
//!   cargo run --release --features metal -- data=data/g1 hidden=512 superbatches=70 out=runs/BG1-512
//!
//! Options (key=value): data (a directory of .bin files, val.bin skipped, or
//! comma-separated files), hidden (512), superbatches (70; one = 6104 batches
//! of 16384 = 100M positions), lr (0.001), final_lr (0.00001), wdl (0.25),
//! schedule (exp | cosine), out (runs/bullet), save_rate (10), threads (4),
//! seed.
use std::{collections::HashMap, path::PathBuf, sync::Arc};

use bullet_lib::{
    game::{
        inputs::{ChessBucketsMirrored, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::ValueTrainerBuilder,
};
use bullet_trainer::reader::DataReader;
use bulletformat::ChessBoard;

const OUTPUT_BUCKETS: usize = 8;
const L1: usize = 16;
const L2: usize = 32;
/// Our kb16 layout (train/ironrook.py `_kb16`), by rank, files a-d (mirrored).
#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  8,  9,  9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];
const INPUT_BUCKETS: usize = get_num_buckets(&BUCKET_LAYOUT);
const RECORD: usize = 32;

/// One of our 32-byte records (src/data.rs `pack`) as bullet's ChessBoard:
/// occupancy, piece nibbles (type | colour << 3) in square order, side to
/// move at 24, white's score at 26..28, white's result (0/1/2) at 28.
fn convert(r: &[u8]) -> ChessBoard {
    let occ = u64::from_le_bytes(r[0..8].try_into().unwrap());
    let mut bbs = [0u64; 8];
    let mut b = occ;
    let mut i = 0;
    while b != 0 {
        let sq = b.trailing_zeros();
        b &= b - 1;
        let nib = (r[8 + i / 2] >> (4 * (i % 2))) & 15;
        i += 1;
        bbs[usize::from(nib >> 3)] |= 1 << sq;
        bbs[2 + usize::from(nib & 7)] |= 1 << sq;
    }
    let score = i16::from_le_bytes([r[26], r[27]]);
    ChessBoard::from_raw(bbs, usize::from(r[24]), score, f32::from(r[28]) / 2.0).expect("bad record")
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Random sampling over memory-mapped .bin files (no shuffled copy needed):
/// a buffer is filled with blocks of consecutive records from random places,
/// shuffled, and handed out; repeated until the trainer stops.
#[derive(Clone)]
struct RecordReader {
    files: Arc<Vec<PathBuf>>,
    seed: u64,
    threads: usize,
}

const BLOCK: u64 = 1024; // records read together (32 KB)
const BUFFER: usize = 1 << 24; // 16M records (512 MB) shuffled together

impl DataReader<ChessBoard> for RecordReader {
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, _skip_count: usize, mut f: F) {
        let maps: Vec<memmap2::Mmap> = self
            .files
            .iter()
            .map(|p| unsafe { memmap2::Mmap::map(&std::fs::File::open(p).expect("open data")).expect("mmap data") })
            .collect();
        let counts: Vec<u64> = maps.iter().map(|m| (m.len() / RECORD) as u64).collect();
        let mut starts = vec![0u64];
        for c in &counts {
            starts.push(starts.last().unwrap() + c);
        }
        let total = *starts.last().unwrap();
        assert!(total > BLOCK, "no data");
        let mut buf = vec![ChessBoard::default(); BUFFER];
        let mut round = 0u64;
        loop {
            round += 1;
            let part = BUFFER.div_ceil(self.threads);
            std::thread::scope(|s| {
                for (t, out) in buf.chunks_mut(part).enumerate() {
                    let (maps, counts, starts) = (&maps, &counts, &starts);
                    let mut rng = Rng(self.seed ^ (round << 20) ^ (t as u64) << 8);
                    s.spawn(move || {
                        let mut k = 0;
                        while k < out.len() {
                            let g = rng.next() % total;
                            let i = starts.partition_point(|&x| x <= g) - 1;
                            let first = (g - starts[i]).min(counts[i].saturating_sub(BLOCK));
                            let last = (first + BLOCK).min(counts[i]);
                            for r in first..last {
                                if k == out.len() {
                                    break;
                                }
                                let at = r as usize * RECORD;
                                out[k] = convert(&maps[i][at..at + RECORD]);
                                k += 1;
                            }
                        }
                    });
                }
            });
            let mut rng = Rng(self.seed ^ round.wrapping_mul(0xA24B_AED4_963E_E407));
            for i in (1..buf.len()).rev() {
                buf.swap(i, (rng.next() % (i as u64 + 1)) as usize);
            }
            for chunk in buf.chunks(1 << 18) {
                if f(chunk) {
                    return;
                }
            }
        }
    }
}

/// The largest folded feature weight an 8-bit net can hold (127 at QA = 255).
const FT8_MAX: f32 = 127.0 / 255.0;

fn main() {
    let args: HashMap<String, String> = std::env::args()
        .skip(1)
        .filter_map(|a| a.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect();
    let get = |k: &str, d: &str| args.get(k).cloned().unwrap_or_else(|| d.to_string());
    let hidden: usize = get("hidden", "512").parse().unwrap();
    let superbatches: usize = get("superbatches", "70").parse().unwrap();
    let initial_lr: f32 = get("lr", "0.001").parse().unwrap();
    let final_lr: f32 = get("final_lr", "0.00001").parse().unwrap();
    let wdl: f32 = get("wdl", "0.25").parse().unwrap();
    let out = get("out", "runs/bullet");
    let save_rate: usize = get("save_rate", "10").parse().unwrap();
    let threads: usize = get("threads", "4").parse().unwrap();
    let seed: u64 = get("seed", "1").parse().unwrap();
    let batches: usize = get("batches", "6104").parse().unwrap();
    // ft8=1: the engine keeps the feature weights in 8 bits (net version 5,
    // as Stockfish): the folded weight (bucket + factoriser) is clamped to
    // +-127/255 in the forward pass (gradient passed through), so training
    // sees exactly the net the engine runs.
    let ft8 = get("ft8", "0") == "1";
    // resume=<checkpoint dir>: start from that checkpoint's weights and
    // optimiser state (fine-tuning), with this run's schedule.
    let resume = args.get("resume").cloned();
    println!("ft8 {ft8}, resume {resume:?}");

    let data = get("data", "data/g1");
    let mut files: Vec<PathBuf> = if PathBuf::from(&data).is_dir() {
        std::fs::read_dir(&data)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "bin") && p.file_name().is_some_and(|n| n != "val.bin"))
            .collect()
    } else {
        data.split(',').map(PathBuf::from).collect()
    };
    files.sort();
    println!("data: {} files", files.len());

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
        // f32 in our layout (train/from_bullet.py quantises with our exporter):
        // ft [inputs][H] with the factoriser folded in, ft bias [H],
        // l1 [B][16][H], l1 bias [B][16], l2 [B][32][16], l2 bias [B][32],
        // l3 [B][32], l3 bias [B].
        .save_format(&[
            SavedFormat::id("l0w").transform(move |store, weights| {
                let factoriser = store.get("l0f").values.f32().repeat(INPUT_BUCKETS);
                let lim = if ft8 { FT8_MAX } else { f32::MAX };
                weights.into_iter().zip(factoriser).map(|(a, b)| (a + b).clamp(-lim, lim)).collect()
            }),
            SavedFormat::id("l0b"),
            SavedFormat::id("l1w").transpose(),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0f = builder.new_weights("l0f", Shape::new(hidden, 768), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", 768 * INPUT_BUCKETS, hidden);
            l0.init_with_effective_input_size(32);
            l0.weights = l0.weights + l0f.repeat(INPUT_BUCKETS);
            if ft8 {
                l0.weights = l0.weights.clip_pass_through_grad(-FT8_MAX, FT8_MAX);
            }

            let l1 = builder.new_affine("l1", hidden, OUTPUT_BUCKETS * L1);
            let l2 = builder.new_affine("l2", L1, OUTPUT_BUCKETS * L2);
            let l3 = builder.new_affine("l3", L2, OUTPUT_BUCKETS);

            let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let stm_hidden = ft(stm_inputs, 0, hidden / 2) * ft(stm_inputs, hidden / 2, hidden);
            let ntm_hidden = ft(ntm_inputs, 0, hidden / 2) * ft(ntm_inputs, hidden / 2, hidden);

            let hl1 = stm_hidden.concat(ntm_hidden);
            let hl2 = l1.forward(hl1).select(output_buckets).screlu();
            let hl3 = l2.forward(hl2).select(output_buckets).screlu();
            l3.forward(hl3).select(output_buckets)
        });

    // The engine keeps the feature transformer in 16 bits and l1 in 8 bits:
    // folded weights within +-1.98 (0.99 each for bucket and factoriser),
    // l1 within +-1.98 (the default). l1's bias, l2 and l3 are f32 there.
    let half = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", half);
    trainer.optimiser.set_params_for_weight("l0f", half);
    let free = AdamWParams { max_weight: 1e4, min_weight: -1e4, ..Default::default() };
    for w in ["l1b", "l2w", "l2b", "l3w", "l3b"] {
        trainer.optimiser.set_params_for_weight(w, free);
    }

    if let Some(dir) = &resume {
        trainer.load_from_checkpoint(dir);
        println!("resumed from {dir}");
    }

    let steps = TrainingSteps { batch_size: 16_384, batches_per_superbatch: batches, start_superbatch: 1, end_superbatch: superbatches };
    let settings = LocalSettings { threads, test_set: None, output_directory: &out, batch_queue_size: 64 };
    let reader = RecordReader { files: Arc::new(files), seed, threads };
    let net_id = std::path::Path::new(&out).file_name().unwrap().to_string_lossy().to_string();
    if get("schedule", "exp") == "cosine" {
        let schedule = TrainingSchedule {
            net_id,
            eval_scale: 400.0,
            steps,
            wdl_scheduler: wdl::ConstantWDL { value: wdl },
            lr_scheduler: lr::CosineDecayLR { initial_lr, final_lr, final_superbatch: superbatches },
            save_rate,
        };
        trainer.run(&schedule, &settings, &reader);
    } else {
        let schedule = TrainingSchedule {
            net_id,
            eval_scale: 400.0,
            steps,
            wdl_scheduler: wdl::ConstantWDL { value: wdl },
            lr_scheduler: lr::ExponentialDecayLR { initial_lr, final_lr, final_superbatch: superbatches },
            save_rate,
        };
        trainer.run(&schedule, &settings, &reader);
    }

    // Raw outputs (x 400 = centipawns) for train/from_bullet.py to compare.
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "8/5k2/8/3K4/8/8/4P3/8 b - - 0 1",
    ] {
        println!("raw {fen} {:.6}", trainer.eval_raw_output(fen)[0]);
    }
}
