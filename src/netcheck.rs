//! Nets with extra inputs against the checkpoint they were exported from: how
//! closely the engine follows it (`xcheck`), and the correction of the part of
//! its rounding error that is the same everywhere (`calibrate`).
use crate::datagen::eval_afresh;
use crate::nnue::{Network, bucket, inputs_of};
use crate::position::Position;

const B: usize = 8;
const L2: usize = 32;

/// A trainer checkpoint in floating point (`quantised.bin`; layout in
/// bullet/src/bin/threats.rs), of the same shape as `net`.
struct FloatNet<'a> {
    net: &'a Network,
    w: Vec<f32>,
    layout: [u8; 64],
    l1: usize,
    dual: bool,
    /// Where each part starts: ft, ft bias, extra rows, L1, its bias, L2, its bias, output, its bias, material, direct.
    at: [usize; 11],
}

impl<'a> FloatNet<'a> {
    fn load(ckpt: &str, net: &'a Network) -> Result<FloatNet<'a>, String> {
        // The trainer's king buckets (bullet/src/bin/threats.rs layout64, train/ironrook.py
        // _kb16 / _kb32): kb16, or with 32 buckets each square of the mirrored half.
        const KB16: [u8; 32] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 12, 12, 13, 13, 14, 14, 15, 15, 14, 14, 15, 15];
        let kb = net.kbuckets;
        let layout: [u8; 64] = std::array::from_fn(|sq| {
            let (r, f) = (sq / 8, sq % 8);
            let i = r * 4 + if f < 4 { f } else { 7 - f };
            if kb == 32 && net.per_band == 0 { i as u8 } else { KB16[i] }
        });
        if net.layout != layout {
            return Err("the net's king-bucket layout differs from the trainer's".into());
        }
        if net.x.rows == 0 {
            return Err("this net has no extra inputs (use checknet)".into());
        }
        let bytes = std::fs::read(format!("{ckpt}/quantised.bin")).map_err(|e| format!("{ckpt}/quantised.bin: {e}"))?;
        let w: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let l1 = net.layers.as_ref().map_or(16, |l| l.l1);
        let dual = net.layers.as_ref().is_some_and(|l| l.dual);
        let (l2_in, l3_in) = if dual { (2 * l1, 2 * l1 + 2 * L2) } else { (l1, L2) };
        let (k, xr) = (768 * kb, net.x.rows);
        let fixed = B * l1 + B * L2 * l2_in + B * L2 + B * l3_in + B;
        let h = w.len().saturating_sub(fixed) / (k + 1 + xr + B * l1);
        let mats = if net.mat.is_empty() { 0 } else { 768 * B };
        let direct = net.layers.as_ref().map_or(0, |l| l.direct.len());
        let used = k * h + h + xr * h + B * l1 * h + fixed + mats + direct;
        if h != net.hidden || w.len() < used || w.len() - used >= 16 {
            return Err(format!("checkpoint has {} floats: hidden {h} vs the net's {} (extra rows {xr})", w.len(), net.hidden));
        }
        let mut at = [0; 11];
        for (i, len) in [k * h, h, xr * h, B * l1 * h, B * l1, B * L2 * l2_in, B * L2, B * l3_in, B, mats].into_iter().enumerate() {
            at[i + 1] = at[i] + len;
        }
        Ok(FloatNet { net, w, layout, l1, dual, at })
    }

    /// The output bucket, L1's sums before their bias, and the material output.
    fn l1_sums(&self, pos: &Position, with_x: bool) -> (usize, Vec<f32>, f32) {
        let h = self.net.hidden;
        let part = |i: usize| &self.w[self.at[i]..];
        let (ft_w, ft_b, x_w, l1_w, mat_w) = (part(0), &part(1)[..h], part(2), part(3), part(9));
        let mut x = vec![0f32; h];
        let b = bucket(pos.occ().count_ones(), B);
        let mut mat = 0f32;
        for (side, persp) in [pos.stm, pos.stm ^ 1].into_iter().enumerate() {
            let (mut psq, mut rows) = (Vec::new(), Vec::new());
            inputs_of(pos, &self.layout, true, self.net.per_band, &self.net.x, persp, &mut psq, &mut rows);
            let mut acc = ft_b.to_vec();
            for &f in &psq {
                if !self.net.mat.is_empty() {
                    mat += mat_w[(f as usize % 768) * B + b] * if side == 0 { 0.5 } else { -0.5 };
                }
                for (a, &v) in acc.iter_mut().zip(&ft_w[f as usize * h..][..h]) {
                    *a += v;
                }
            }
            if with_x {
                for &r in &rows {
                    for (a, &v) in acc.iter_mut().zip(&x_w[r as usize * h..][..h]) {
                        *a += v;
                    }
                }
            }
            for j in 0..h / 2 {
                x[side * h / 2 + j] = acc[j].clamp(0.0, 1.0) * acc[j + h / 2].clamp(0.0, 1.0);
            }
        }
        let z = (0..self.l1).map(|o| l1_w[(b * self.l1 + o) * h..][..h].iter().zip(&x).map(|(a, c)| a * c).sum::<f32>()).collect();
        (b, z, mat)
    }

    /// The trainer's forward pass, in centipawns.
    fn eval(&self, pos: &Position, with_x: bool) -> f64 {
        let part = |i: usize| &self.w[self.at[i]..];
        let (l1_b, l2_w, l2_b, l3_w, l3_b) = (part(4), part(5), part(6), part(7), part(8));
        let l1 = self.l1;
        let (b, mut z1, mat) = self.l1_sums(pos, with_x);
        for (o, z) in z1.iter_mut().enumerate() {
            *z += l1_b[b * l1 + o];
        }
        let direct: f32 = match &self.net.layers {
            Some(l) if !l.direct.is_empty() => part(10)[b * l1..][..l1].iter().zip(&z1).map(|(w, z)| w * z).sum(),
            _ => 0.0,
        };
        let clip = |v: &f32| v.clamp(0.0, 1.0);
        let layer2 = |h1: &[f32]| -> Vec<f32> {
            let n = h1.len();
            (0..L2).map(|p| l2_b[b * L2 + p] + l2_w[(b * L2 + p) * n..][..n].iter().zip(h1).map(|(a, c)| a * c).sum::<f32>()).collect()
        };
        let output = |t: &[f32]| l3_b[b] + l3_w[b * t.len()..][..t.len()].iter().zip(t).map(|(a, c)| a * c).sum::<f32>();
        let out = if self.dual {
            // Squared and plain copies of each layer; the output reads both, plus the last L1 output unclipped.
            let h1: Vec<f32> = z1.iter().map(|v| clip(v).powi(2)).chain(z1.iter().map(clip)).collect();
            let z2 = layer2(&h1);
            let all: Vec<f32> = h1.iter().copied().chain(z2.iter().map(|v| clip(v).powi(2))).chain(z2.iter().map(clip)).collect();
            output(&all) + z1[l1 - 1]
        } else {
            let h1: Vec<f32> = z1.iter().map(|v| clip(v).powi(2)).collect();
            output(&layer2(&h1).iter().map(|v| clip(v).powi(2)).collect::<Vec<f32>>())
        };
        f64::from(out + mat + direct) * 400.0
    }
}

/// L1's sums before their bias as the engine computes them, in the float net's units.
fn engine_l1_sums(net: &Network, pos: &Position) -> Vec<f32> {
    let h = net.hidden;
    let l = net.layers.as_ref().expect("a layered net");
    let mut s = vec![0i32; h];
    for (side, persp) in [pos.stm, pos.stm ^ 1].into_iter().enumerate() {
        let (mut psq, mut rows) = (Vec::new(), Vec::new());
        inputs_of(pos, &net.layout, net.mirror, net.per_band, &net.x, persp, &mut psq, &mut rows);
        let mut acc: Vec<i32> = net.ft_b.iter().map(|&v| v.into()).collect();
        for &f in &psq {
            let at = f as usize * h;
            for (j, a) in acc.iter_mut().enumerate() {
                *a += if net.ft_w8.is_empty() { net.ft_w[at + j].into() } else { i32::from(net.ft_w8[at + j]) };
            }
        }
        for &r in &rows {
            for (a, &v) in acc.iter_mut().zip(&net.x_w[r as usize * h..][..h]) {
                *a += i32::from(v);
            }
        }
        for j in 0..h / 2 {
            s[side * h / 2 + j] = (acc[j].clamp(0, 255) * acc[j + h / 2].clamp(0, 255)) >> 9;
        }
    }
    let b = bucket(pos.occ().count_ones(), net.buckets);
    let sum = |o: usize| l.l1_w[o * h..][..h].iter().zip(&s).map(|(&w, &v)| i32::from(w) * v).sum::<i32>();
    (b * l.l1..(b + 1) * l.l1).map(|o| sum(o) as f32 * l.l1_s[o]).collect()
}

/// `ironrook calibrate <checkpoint dir> <net> <records> <out net> [n]`: L1's
/// weights are rounded to 8 bits (and its inputs to 7), and part of that error
/// is the same in every position: the sums come out a little high or low, and
/// with them the score. Measures each L1 output's mean error against the
/// checkpoint on `n` positions spread over `records`, and writes the net with
/// it taken off L1's biases. Check the result with `xcheck` on other records.
pub fn calibrate(ckpt: &str, net_path: &str, records: &str, out: &str, n: usize) -> Result<(), String> {
    crate::attacks::init();
    let mut file = std::fs::read(net_path).map_err(|e| format!("{net_path}: {e}"))?;
    let net = Network::from_bytes(&file)?;
    let float = FloatNet::load(ckpt, &net)?;
    let l = net.layers.as_ref().ok_or("not a layered net")?;
    if l.int.is_some() {
        return Err("integer heads are not supported".into());
    }
    let val = std::fs::read(records).map_err(|e| format!("{records}: {e}"))?;
    let total = val.len() / 32;
    let n = n.min(total);
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    let sums = |t: usize| {
        let (mut err, mut count) = (vec![0f64; B * l.l1], [0u32; B]);
        for i in (t..n).step_by(threads) {
            let pos = crate::data::unpack(&val[(i * total / n) * 32..][..32]).position();
            let (b, want, _) = float.l1_sums(&pos, true);
            count[b] += 1;
            for (o, (got, want)) in engine_l1_sums(&net, &pos).into_iter().zip(want).enumerate() {
                err[b * l.l1 + o] += f64::from(got - want);
            }
        }
        (err, count)
    };
    let parts: Vec<_> = std::thread::scope(|s| {
        let sums = &sums;
        let running: Vec<_> = (0..threads).map(|t| s.spawn(move || sums(t))).collect();
        running.into_iter().map(|r| r.join().expect("calibration thread")).collect()
    });
    let count: [u32; B] = std::array::from_fn(|b| parts.iter().map(|p| p.1[b]).sum());
    if count.iter().any(|&c| c < 200) {
        return Err(format!("too few positions in some output buckets: {count:?}"));
    }
    // L1's biases follow the feature layer, the extra rows and L1's weights; they lead the f32 part.
    let ft = if net.ft_w8.is_empty() { 2 * net.ft_w.len() } else { net.ft_w8.len() } + 2 * net.ft_b.len() + net.x_w.len();
    let at = crate::nnue::HEADER_V5 + ft + l.l1_w.len();
    for (i, &bias) in l.l1_b.iter().enumerate() {
        let err: f64 = parts.iter().map(|p| p.0[i]).sum::<f64>() / f64::from(count[i / l.l1]);
        let bytes = &mut file[at + 4 * i..][..4];
        assert_eq!(bytes, bias.to_le_bytes(), "L1 bias {i} is not where the file format says");
        bytes.copy_from_slice(&((f64::from(bias) - err) as f32).to_le_bytes());
    }
    std::fs::write(out, &file).map_err(|e| format!("{out}: {e}"))?;
    println!("calibrate: {n} positions, {count:?} by output bucket; wrote {out}");
    Ok(())
}

/// `ironrook xcheck <checkpoint dir> <net> <val records> [n]`: for nets with
/// extra inputs (threats, pawn pairs, fifty-move buckets), whose features only
/// the engine computes (so `train/from_bullet.py --x` writes no .check file).
/// Evaluates the trainer's f32 checkpoint (`quantised.bin`, layout in
/// bullet/src/bin/threats.rs) in floating point with the trainer's forward pass
/// and the engine's own feature code, on `n` held-out records spread over the
/// file, and compares it with the exported net's integer evaluation from a full
/// rebuild. Quantisation error is a few centipawns; a wrong layout, row order or
/// orientation is hundreds. Also reports how much the extra rows move the float
/// evaluation, so a check on zero rows cannot pass unnoticed.
pub fn xcheck(ckpt: &str, net_path: &str, val_path: &str, n: usize) -> bool {
    crate::attacks::init();
    let net = match Network::load(net_path) {
        Ok(n) => n,
        Err(e) => {
            println!("xcheck: {e}");
            return false;
        }
    };
    let float = match FloatNet::load(ckpt, &net) {
        Ok(f) => f,
        Err(e) => {
            println!("xcheck: {e}");
            return false;
        }
    };
    let val = std::fs::read(val_path).expect("read val records");
    let total = val.len() / 32;
    let n = n.min(total).max(1);
    let (mut sum, mut sum_abs, mut max_abs, mut over, mut x_abs) = (0f64, 0f64, 0f64, 0usize, 0f64);
    // Least-squares fit engine = a * float + b, and the error on everyday evaluations.
    let (mut sx, mut sy, mut sxx, mut sxy, mut near, mut near_abs) = (0f64, 0f64, 0f64, 0f64, 0usize, 0f64);
    let mut worst: Vec<(f64, String, i32, f64)> = Vec::new();
    let mut dump = std::env::var("IRONROOK_XCHECK_DUMP").ok().map(|p| std::fs::File::create(p).expect("create dump"));
    for i in 0..n {
        let r = crate::data::unpack(&val[(i * total / n) * 32..][..32]);
        let pos = r.position();
        let want = float.eval(&pos, true);
        x_abs += (want - float.eval(&pos, false)).abs();
        let got = eval_afresh(&net, &pos);
        let d = f64::from(got) - want;
        let g = f64::from(got);
        (sx, sy, sxx, sxy) = (sx + want, sy + g, sxx + want * want, sxy + want * g);
        if want.abs() < 300.0 {
            near += 1;
            near_abs += d.abs();
        }
        sum += d;
        sum_abs += d.abs();
        max_abs = max_abs.max(d.abs());
        over += usize::from(d.abs() > 25.0);
        worst.push((d.abs(), pos.to_fen(), got, want));
        if let Some(f) = dump.as_mut() {
            use std::io::Write;
            writeln!(f, "{};{got};{want:.2}", pos.to_fen()).unwrap();
        }
    }
    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    let nf = n as f64;
    let slope = (nf * sxy - sx * sy) / (nf * sxx - sx * sx);
    let near_mean = near_abs / near.max(1) as f64;
    println!(
        "xcheck: {n} positions, engine - float: mean {:+.2} cp, mean |d| {:.2} ({near_mean:.2} within 300 cp), max |d| {max_abs:.1}, \
         {over} over 25 cp; fit engine = {slope:.4} x float {:+.2}; the extra rows move the float eval by {:.1} cp on average",
        sum / nf, sum_abs / nf, (sy - slope * sx) / nf, x_abs / nf
    );
    for (d, fen, got, want) in worst.iter().take(3) {
        println!("  worst: {fen}: engine {got}, float {want:.1} ({d:.1})");
    }
    // Rounding costs a few cp (2026-12-07, 2000 G1 validation records: plain
    // BG1-1024 float vs integer mean |d| 4.8, 15 over 25 cp; TG1-1024 at
    // superbatch 60 with 8-bit threat rows 8.0, 128 over 25 cp, fit slope
    // 1.003): noise growing with the evaluation. A layout, row-order or
    // orientation error moves the slope and the everyday error far more.
    // Zero extra rows would make the check moot.
    let ok = (slope - 1.0).abs() < 0.03 && near_mean < 8.0 && (over as f64) < nf * 0.1 && x_abs / nf > 1.0;
    println!("xcheck: {}", if ok { "OK" } else { "FAILED" });
    ok
}
