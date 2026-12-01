//! A small hand-written evaluation: tapered material, piece-square terms made
//! from simple geometry, mobility, pawn structure, bishop pair, rooks on open
//! files. Untuned and deliberately plain: it only has to be good enough to
//! search out the first self-play data, which trains the first NNUE.

use crate::attacks::*;
use crate::position::Position;
use crate::types::*;

pub const PHASE_INC: [i32; 6] = [0, 1, 1, 2, 4, 0];
const MG_VALUE: [i32; 6] = [90, 330, 350, 480, 1000, 0];
const EG_VALUE: [i32; 6] = [120, 300, 320, 540, 980, 0];

const fn min(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}

/// Piece-square value for a white piece of type `pt` on `sq`.
const fn pst_value(pt: usize, sq: usize, eg: bool) -> i32 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let center = min(f, 7 - f) + min(r, 7 - r); // 0 (corner) ..= 6 (centre)
    let central_file = f == 3 || f == 4;
    match pt {
        PAWN => {
            let adv_mg = [0, 0, 0, 5, 12, 25, 45, 0];
            let adv_eg = [0, 0, 5, 12, 25, 45, 80, 0];
            if eg {
                adv_eg[r as usize]
            } else {
                adv_mg[r as usize] + if central_file && r >= 2 && r <= 4 { 12 } else { 0 }
            }
        }
        KNIGHT => {
            if eg { 6 * center - 18 } else { 8 * center - 24 }
        }
        BISHOP => {
            if eg { 3 * center - 9 } else { 4 * center - 8 - if r == 0 { 10 } else { 0 } }
        }
        ROOK => {
            if eg {
                if r == 6 { 12 } else { 0 }
            } else {
                (if r == 6 { 20 } else { 0 }) + if central_file { 6 } else { 0 }
            }
        }
        QUEEN => {
            if eg { 4 * center - 12 } else { 2 * center - 6 }
        }
        _ => {
            if eg {
                9 * center - 27
            } else {
                let rank_pen = [0, 20, 45, 70, 90, 100, 100, 100];
                let file_bonus = [15, 25, 10, -10, -10, -5, 25, 15];
                file_bonus[f as usize] - rank_pen[r as usize]
            }
        }
    }
}

const fn build_pst(eg: bool) -> [[i32; 64]; 6] {
    let mut t = [[0; 64]; 6];
    let mut pt = 0;
    while pt < 6 {
        let mut sq = 0;
        while sq < 64 {
            let base = if eg { EG_VALUE[pt] } else { MG_VALUE[pt] };
            t[pt][sq] = base + pst_value(pt, sq, eg);
            sq += 1;
        }
        pt += 1;
    }
    t
}

static PST_MG: [[i32; 64]; 6] = build_pst(false);
static PST_EG: [[i32; 64]; 6] = build_pst(true);

/// Squares in front of a pawn on its own and the two neighbouring files.
const fn passed_masks() -> [[u64; 64]; 2] {
    let mut m = [[0u64; 64]; 2];
    let mut sq = 0;
    while sq < 64 {
        let r = sq / 8;
        let f = sq % 8;
        let mut files = FILE_A << f;
        if f > 0 {
            files |= FILE_A << (f - 1);
        }
        if f < 7 {
            files |= FILE_A << (f + 1);
        }
        // White: ranks above r. Black: ranks below r.
        let above = if r == 7 { 0 } else { !0u64 << (8 * (r + 1)) };
        let below = if r == 0 { 0 } else { !0u64 >> (8 * (8 - r)) };
        m[0][sq] = files & above;
        m[1][sq] = files & below;
        sq += 1;
    }
    m
}

static PASSED_MASK: [[u64; 64]; 2] = passed_masks();

const PASSED_MG: [i32; 8] = [0, 5, 10, 15, 30, 50, 80, 0];
const PASSED_EG: [i32; 8] = [0, 10, 20, 35, 60, 100, 150, 0];

/// Mobility weight (mg, eg) per attacked square, and the count treated as zero.
const MOBILITY: [(i32, i32, i32); 6] = [(0, 0, 0), (4, 4, 4), (5, 5, 6), (2, 4, 7), (1, 2, 13), (0, 0, 0)];

fn side_terms(pos: &Position, us: usize) -> (i32, i32, i32) {
    let them = us ^ 1;
    let occ = pos.occ();
    let ours = pos.colors[us];
    let flip = if us == WHITE { 0 } else { 56 };
    let (mut mg, mut eg, mut phase) = (0, 0, 0);

    let my_pawns = pos.pieces_of(us, PAWN);
    let their_pawns = pos.pieces_of(them, PAWN);
    let mut their_pawn_att = 0u64;
    let mut tp = their_pawns;
    while tp != 0 {
        their_pawn_att |= PAWN_ATTACKS[them][pop_lsb(&mut tp)];
    }
    let safe = !ours & !their_pawn_att;

    for pt in PAWN..=KING {
        let mut b = pos.pieces_of(us, pt);
        while b != 0 {
            let sq = pop_lsb(&mut b);
            let rsq = sq ^ flip;
            mg += PST_MG[pt][rsq];
            eg += PST_EG[pt][rsq];
            phase += PHASE_INC[pt];
            let att = match pt {
                KNIGHT => KNIGHT_ATTACKS[sq],
                BISHOP => bishop_attacks(sq, occ),
                ROOK => rook_attacks(sq, occ),
                QUEEN => queen_attacks(sq, occ),
                _ => 0,
            };
            if att != 0 {
                let (wm, we, zero) = MOBILITY[pt];
                let n = (att & safe).count_ones() as i32 - zero;
                mg += wm * n;
                eg += we * n;
            }
            if pt == ROOK {
                let file = file_bb(file_of(sq));
                if file & my_pawns == 0 {
                    let open = file & their_pawns == 0;
                    mg += if open { 25 } else { 12 };
                    eg += if open { 10 } else { 5 };
                }
            }
            if pt == PAWN {
                let rel_rank = rank_of(rsq);
                if PASSED_MASK[us][sq] & their_pawns == 0 {
                    mg += PASSED_MG[rel_rank];
                    eg += PASSED_EG[rel_rank];
                }
                let f = file_of(sq);
                let mut neighbours = 0u64;
                if f > 0 {
                    neighbours |= file_bb(f - 1);
                }
                if f < 7 {
                    neighbours |= file_bb(f + 1);
                }
                if neighbours & my_pawns == 0 {
                    mg -= 10;
                    eg -= 12;
                }
            }
        }
    }
    for f in 0..8 {
        let n = (file_bb(f) & my_pawns).count_ones() as i32;
        if n > 1 {
            mg -= 10 * (n - 1);
            eg -= 20 * (n - 1);
        }
    }
    if pos.pieces_of(us, BISHOP).count_ones() >= 2 {
        mg += 25;
        eg += 50;
    }
    (mg, eg, phase)
}

/// Static evaluation in centipawns from the side to move's point of view.
pub fn evaluate(pos: &Position) -> i32 {
    let (wmg, weg, wph) = side_terms(pos, WHITE);
    let (bmg, beg, bph) = side_terms(pos, BLACK);
    let phase = (wph + bph).min(24);
    let mg = wmg - bmg;
    let eg = weg - beg;
    let score = (mg * phase + eg * (24 - phase)) / 24;
    let score = if pos.stm == WHITE { score } else { -score };
    score + 10 // tempo
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric() {
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            // Mirror: flip ranks and swap colours.
            let mirrored = mirror_fen(fen);
            let m = Position::from_fen(&mirrored).unwrap();
            assert_eq!(evaluate(&pos), evaluate(&m), "{fen} vs {mirrored}");
        }
    }

    fn mirror_fen(fen: &str) -> String {
        let parts: Vec<&str> = fen.split(' ').collect();
        let board: Vec<String> = parts[0]
            .split('/')
            .rev()
            .map(|r| r.chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect())
            .collect();
        let side = if parts[1] == "w" { "b" } else { "w" };
        let castle: String = parts[2]
            .chars()
            .map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() })
            .collect();
        format!("{} {} {} - 0 1", board.join("/"), side, castle)
    }
}
