//! Shared by the trainers: random sampling over our 32-byte `.bin` records.
use std::{path::PathBuf, sync::Arc};

use bullet_trainer::reader::DataReader;

/// Bytes per record (src/data.rs `pack`).
pub const RECORD: usize = 32;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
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
/// `convert` turns one record into what the trainer reads; `keep`, when set,
/// decides per record (given a random number) whether it is used at all.
#[derive(Clone)]
pub struct RecordReader<T> {
    pub files: Arc<Vec<PathBuf>>,
    pub seed: u64,
    pub threads: usize,
    pub convert: fn(&[u8]) -> T,
    pub keep: Option<fn(&[u8], u64) -> bool>,
}

/// Records read together: 1024 (32 KB) by default. On a network disk with few
/// IOPS (a Google standard persistent disk: ~750 random reads/s), small random
/// blocks starve the GPU; IRONROOK_BLOCK=65536 (2 MB) reads at the disk's
/// sequential speed, each 16M-record buffer still drawn from hundreds of places.
fn block() -> u64 {
    std::env::var("IRONROOK_BLOCK").ok().and_then(|v| v.parse().ok()).filter(|&b: &u64| b >= 1).unwrap_or(1024)
}
/// Records shuffled together: 16M (512 MB).
pub const BUFFER: usize = 1 << 24;

impl<T: Copy + Default + Send + Sync + 'static> DataReader<T> for RecordReader<T> {
    fn read_chunks<F: FnMut(&[T]) -> bool>(&self, _skip_count: usize, mut f: F) {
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
        let block = block();
        assert!(total > block, "no data");
        // Two buffers: the next one is filled in the background while this one is
        // handed out, so the GPU does not wait for it. The records and their
        // order do not depend on this.
        let (to_fill, empty) = std::sync::mpsc::channel();
        let (filled, full) = std::sync::mpsc::channel();
        for _ in 0..2 {
            to_fill.send(vec![T::default(); BUFFER]).unwrap();
        }
        let fill = |round: u64, buf: &mut [T]| {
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
                            let first = (g - starts[i]).min(counts[i].saturating_sub(block));
                            let last = (first + block).min(counts[i]);
                            if block > 1024 {
                                // A big block: ask for all of it at once (a few large disk
                                // reads instead of one page fault after another).
                                let _ = maps[i].advise_range(memmap2::Advice::WillNeed, first as usize * RECORD, (last - first) as usize * RECORD);
                            }
                            for r in first..last {
                                if k == out.len() {
                                    break;
                                }
                                let at = r as usize * RECORD;
                                let rec = &maps[i][at..at + RECORD];
                                if let Some(keep) = self.keep
                                    && !keep(rec, rng.next())
                                {
                                    continue;
                                }
                                out[k] = (self.convert)(rec);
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
        };
        std::thread::scope(|s| {
            // Ends when the other side is gone: at the latest one buffer later.
            s.spawn(move || {
                for (round, mut buf) in (1u64..).zip(empty) {
                    fill(round, &mut buf);
                    if filled.send(buf).is_err() {
                        return;
                    }
                }
            });
            let to_fill = to_fill; // dropped on return, which ends the thread above
            for buf in full {
                for chunk in buf.chunks(1 << 18) {
                    if f(chunk) {
                        return;
                    }
                }
                let _ = to_fill.send(buf);
            }
        });
    }
}

/// The `.bin` files of `data`: a directory (val.bin left out) or a comma-separated list.
pub fn data_files(data: &str) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = if PathBuf::from(data).is_dir() {
        std::fs::read_dir(data)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "bin") && p.file_name().is_some_and(|n| n != "val.bin"))
            .collect()
    } else {
        data.split(',').map(PathBuf::from).collect()
    };
    files.sort();
    files
}
