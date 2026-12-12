//! ironrook-shuffle: writes training records (32-byte `.bin` records, src/data.rs) in
//! a uniformly random order, so that every block the trainer reads holds
//! positions from many different games.
//!
//! ```text
//! ironrook-shuffle out=shuffled.bin mem=40 seed=1 a.bin b.bin ...
//! ```
//!
//! Unpacked files keep each game's positions together; the trainer's reader
//! shuffles runs of consecutive records within a 16M-record buffer, so a
//! buffer holds only ~160k games. A file written by this tool has no such
//! runs.
//!
//! If the input fits in `mem` GB it is shuffled in memory (read, Fisher-Yates,
//! write). Otherwise each record first goes to one of k random bucket files
//! next to the output (k chosen so a bucket fits in `mem` with room to spare),
//! then each bucket is shuffled in memory and appended. The output is written
//! as `<out>.part` and renamed when complete; its size is checked against the
//! input.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

const RECORD: usize = 32;

/// splitmix64.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in 0..n (multiply-shift).
    fn below(&mut self, n: u64) -> u64 {
        ((self.next() as u128 * n as u128) >> 64) as u64
    }
}

/// Fisher-Yates over whole records.
fn shuffle(buf: &mut [u8], rng: &mut Rng) {
    let (recs, rest) = buf.as_chunks_mut::<RECORD>();
    assert!(rest.is_empty());
    for i in (1..recs.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        recs.swap(i, j);
    }
}

fn read_into(path: &str, buf: &mut Vec<u8>) {
    File::open(path).and_then(|mut f| f.read_to_end(buf)).unwrap_or_else(|e| panic!("{path}: {e}"));
}

fn main() {
    let mut out = None;
    let mut mem_gb = 40.0f64;
    let mut seed = 1u64;
    let mut inputs = Vec::new();
    for a in std::env::args().skip(1) {
        match a.split_once('=') {
            Some(("out", v)) => out = Some(v.to_string()),
            Some(("mem", v)) => mem_gb = v.parse().expect("mem=GB"),
            Some(("seed", v)) => seed = v.parse().expect("seed=n"),
            _ => inputs.push(a),
        }
    }
    let out = out.expect("usage: ironrook-shuffle out=<file> [mem=GB] [seed=n] <input .bin files>");
    assert!(!inputs.is_empty(), "no input files");
    let mut total = 0u64;
    for p in &inputs {
        let n = std::fs::metadata(p).unwrap_or_else(|e| panic!("{p}: {e}")).len();
        assert!(n % RECORD as u64 == 0, "{p}: size {n} is not a whole number of records");
        total += n;
    }
    let mem = (mem_gb * 1e9) as u64;
    let mut rng = Rng(seed ^ 0x5348_5546_464C_4521);
    let t0 = Instant::now();
    let part = format!("{out}.part");
    let mut w = BufWriter::with_capacity(8 << 20, File::create(&part).unwrap_or_else(|e| panic!("{part}: {e}")));
    if total <= mem {
        let mut buf = Vec::with_capacity(total as usize);
        for p in &inputs {
            read_into(p, &mut buf);
        }
        assert_eq!(buf.len() as u64, total, "inputs changed while reading");
        eprintln!("read {} records in {:.0} s", total / RECORD as u64, t0.elapsed().as_secs_f64());
        shuffle(&mut buf, &mut rng);
        eprintln!("shuffled at {:.0} s", t0.elapsed().as_secs_f64());
        w.write_all(&buf).expect("write");
    } else {
        // Buckets of ~70% of the memory budget on average, so the largest still fits.
        let k = total.div_ceil(mem * 7 / 10) as usize;
        let names: Vec<String> = (0..k).map(|i| format!("{out}.bucket{i}")).collect();
        let mut buckets: Vec<BufWriter<File>> = names.iter().map(|n| BufWriter::with_capacity(4 << 20, File::create(n).unwrap_or_else(|e| panic!("{n}: {e}")))).collect();
        let mut rec = [0u8; RECORD];
        for p in &inputs {
            let mut r = BufReader::with_capacity(8 << 20, File::open(p).unwrap_or_else(|e| panic!("{p}: {e}")));
            loop {
                match r.read_exact(&mut rec) {
                    Ok(()) => buckets[rng.below(k as u64) as usize].write_all(&rec).expect("write bucket"),
                    Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                    Err(e) => panic!("{p}: {e}"),
                }
            }
        }
        for b in &mut buckets {
            b.flush().expect("flush bucket");
        }
        drop(buckets);
        eprintln!("{k} buckets written in {:.0} s", t0.elapsed().as_secs_f64());
        for n in &names {
            let mut buf = Vec::new();
            read_into(n, &mut buf);
            shuffle(&mut buf, &mut rng);
            w.write_all(&buf).expect("write");
            std::fs::remove_file(n).expect("remove bucket");
            eprintln!("{n} done at {:.0} s", t0.elapsed().as_secs_f64());
        }
    }
    w.flush().expect("flush");
    drop(w);
    let got = std::fs::metadata(&part).expect("output").len();
    assert_eq!(got, total, "output size {got} differs from input {total}; left as {part}");
    std::fs::rename(&part, &out).expect("rename");
    eprintln!("wrote {out}: {} records in {:.0} s", total / RECORD as u64, t0.elapsed().as_secs_f64());
}
