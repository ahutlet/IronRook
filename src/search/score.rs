//! Scores in and out: hash-table form, UCI text, win/draw/loss.

use super::*;

#[inline]
pub(super) fn score_to_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND {
        s + ply as i32
    } else if s <= -MATE_BOUND {
        s - ply as i32
    } else {
        s
    }
}

#[inline]
pub(super) fn score_from_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND {
        s - ply as i32
    } else if s <= -MATE_BOUND {
        s + ply as i32
    } else {
        s
    }
}

pub fn format_score(s: i32) -> String {
    if s >= MATE_IN_MAX {
        format!("mate {}", (MATE - s + 1) / 2)
    } else if s <= -MATE_IN_MAX {
        format!("mate {}", -(MATE + s) / 2)
    } else if s >= MATE_BOUND {
        // A tablebase win, as Stockfish shows it: 200 pawns less the distance.
        format!("cp {}", 20_000 - (TB_WIN - s))
    } else if s <= -MATE_BOUND {
        format!("cp {}", -20_000 + (TB_WIN + s))
    } else {
        format!("cp {s}")
    }
}

/// The win/draw/loss model's parameters for `pieces` on the board: `a`, the
/// score the side to move wins with half the time, and `b`, the slope.
/// Fitted on our own self-play (2026-12-24: 5.4M positions played and scored
/// by TR2-1024 at 5,000 nodes, half of them from games played on to the end;
/// search score against the game's result): the score that wins half the time
/// is ~2.5 pawns of our units with a full board and ~4.6 with 8 pieces or
/// fewer. (TG13's fit of 2026-12-09 was within 20 centipawns of it.)
pub fn wdl_params(pieces: u32) -> (f64, f64) {
    const P: [f64; 5] = [5.0, 11.5, 17.5, 23.5, 29.5];
    const A: [f64; 5] = [456.0, 372.0, 336.0, 288.0, 254.0];
    const B: [f64; 5] = [90.0, 98.0, 120.0, 140.0, 156.0];
    let p = (pieces as f64).clamp(P[0], P[4]);
    let i = (0..4).find(|&i| p <= P[i + 1]).unwrap_or(3);
    let t = (p - P[i]) / (P[i + 1] - P[i]);
    (A[i] + t * (A[i + 1] - A[i]), B[i] + t * (B[i + 1] - B[i]))
}

/// Win/draw/loss chances (per mille, side to move) for a score with `pieces`
/// on the board (`wdl_params`).
pub fn wdl(score: i32, pieces: u32) -> (u32, u32, u32) {
    if score >= MATE_BOUND {
        return (1000, 0, 0);
    }
    if score <= -MATE_BOUND {
        return (0, 0, 1000);
    }
    let (a, b) = wdl_params(pieces);
    let s = score as f64;
    let w = (1000.0 / (1.0 + ((a - s) / b).exp())).round() as u32;
    let l = (1000.0 / (1.0 + ((a + s) / b).exp())).round() as u32;
    (w, 1000 - w - l, l)
}

/// The score for an info line: with `normalize` (NormalizeScore), centipawns
/// scaled as Stockfish's are, so that +1.00 means a 50% chance to win with
/// this much material on the board (`wdl_params`); mates and tablebase
/// results as `format_score`.
pub(super) fn info_score(s: i32, pos: &Position, normalize: bool) -> String {
    if !normalize || s.abs() >= MATE_BOUND {
        return format_score(s);
    }
    format!("cp {}", normalized(s, pos))
}

/// All pieces on the board in pawns, both sides: 78 at the start.
fn material(pos: &Position) -> i32 {
    [(PAWN, 1), (KNIGHT, 3), (BISHOP, 3), (ROOK, 5), (QUEEN, 9)].iter().map(|&(pt, worth)| worth * (pos.pieces_of(WHITE, pt) | pos.pieces_of(BLACK, pt)).count_ones() as i32).sum()
}

/// The net's score, `percent` more on a full board than on a bare one
/// (`MatScale`), and unchanged at 47 pawns' worth of pieces.
pub(super) fn by_material(v: i32, percent: i32, pos: &Position) -> i32 {
    if percent == 0 { v } else { v + v * percent * (material(pos) - 47) / 7800 }
}

/// The net's score `v` with the pieces counted on top once it is near its
/// limit: the last layer is clipped, so a knight, a rook and a queen up all
/// come out at about 1000. From 800 on (in full from 1000) every pawn's worth
/// of material beyond a minor piece adds `per_pawn`; 0 changes nothing. Only
/// for the side the net sees winning: a queen given up for an attack counts
/// for nobody.
pub(super) fn count_when_won(v: i32, per_pawn: i32, pos: &Position) -> i32 {
    const FROM: i32 = 800;
    const FULL: i32 = 200;
    if per_pawn == 0 || v.abs() <= FROM {
        return v;
    }
    let count = |c: usize| {
        [(PAWN, 1), (KNIGHT, 3), (BISHOP, 3), (ROOK, 5), (QUEEN, 9)].iter().map(|&(pt, worth)| worth * pos.pieces_of(c, pt).count_ones() as i32).sum::<i32>()
    };
    let ahead = (count(pos.stm) - count(pos.stm ^ 1)) * v.signum();
    v + v.signum() * (ahead - 3).max(0) * per_pawn * (v.abs() - FROM).min(FULL) / FULL
}

/// `s` in centipawns scaled as Stockfish's are (`info_score`); mate and
/// tablebase scores as they are.
pub fn normalized(s: i32, pos: &Position) -> i32 {
    if s.abs() >= MATE_BOUND {
        return s;
    }
    let (a, _) = wdl_params(pos.occ().count_ones());
    (s as f64 * 100.0 / a).round() as i32
}

/// " wdl W D L" for an info line when asked for (UCI_ShowWDL), else "".
pub(super) fn wdl_text(show: bool, score: i32, pos: &Position) -> String {
    if !show {
        return String::new();
    }
    let (w, d, l) = wdl(score, pos.occ().count_ones());
    format!(" wdl {w} {d} {l}")
}
