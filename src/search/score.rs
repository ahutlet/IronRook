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
/// Fitted on our own self-play (positions played and scored by TR2-1024 at
/// 5,000 nodes; search score against the game's result): the score that wins
/// half the time is ~2.5 pawns of our units with a full board and ~3.7 with 5
/// to 11 pieces. 12 pieces and more: 2026-12-24, 5.4M positions. Fewer:
/// 2026-12-28, 3.7M positions, only from games played on to the end. Games
/// stopped once won leave just the close ones among positions with few pieces,
/// and a fit with them asked for ~4.6 pawns there.
pub fn wdl_params(pieces: u32) -> (f64, f64) {
    const P: [f64; 6] = [4.0, 5.5, 11.5, 17.5, 23.5, 29.5];
    const A: [f64; 6] = [247.0, 371.0, 372.0, 336.0, 288.0, 254.0];
    const B: [f64; 6] = [48.0, 65.0, 98.0, 120.0, 140.0, 156.0];
    let p = (pieces as f64).clamp(P[0], P[5]);
    let i = (0..5).find(|&i| p <= P[i + 1]).unwrap_or(4);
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
