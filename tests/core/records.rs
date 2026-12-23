//! Training data: positions and games come back from their files unchanged.

use crate::common::{Rng, fens, legal, pos, random_games};
use ironrook::data::*;
use ironrook::datagen::{GameData, SKIP};

#[test]
fn positions_come_back() {
    random_games(41, 3, 100, |p, m, _| {
        let mut r = pack(p, -1234, m);
        set_result(&mut r, 2);
        set_ply(&mut r, 17);
        let u = unpack(&r);
        assert_eq!((u.score, u.result, u.best, u.ply1), (-1234, 2, m, 18));
        let q = u.position();
        assert_eq!((q.board.to_vec(), q.stm, q.halfmove), (p.board.to_vec(), p.stm, p.halfmove));
        assert_eq!(u.in_check(), p.in_check(), "{}", p.to_fen());
        assert_eq!(u.squares().len(), p.occ().count_ones() as usize);
    });
}

/// A random game from every test position, with some moves left unscored.
fn games(seed: u64) -> Vec<GameData> {
    let mut rng = Rng(seed);
    let mut out = Vec::new();
    for fen in fens() {
        let start = pos(fen);
        let (mut p, mut moves) = (start.clone(), Vec::new());
        for _ in 0..60 {
            let l = legal(&p);
            if l.is_empty() {
                break;
            }
            let m = l[rng.below(l.len())];
            moves.push((m, if rng.below(4) == 0 { SKIP } else { rng.below(4000) as i16 - 2000 }));
            p.make(m);
        }
        if !moves.is_empty() {
            out.push(GameData { start, moves, result: rng.below(3) as u8, tree: Vec::new() });
        }
    }
    out
}

fn same(a: &GameData, b: &GameData) {
    assert_eq!(a.start.to_fen().split(' ').take(4).collect::<Vec<_>>(), b.start.to_fen().split(' ').take(4).collect::<Vec<_>>());
    assert_eq!((&a.moves, a.result), (&b.moves, b.result));
}

#[test]
fn games_come_back() {
    let all = games(42);
    let bytes: Vec<u8> = all.iter().flat_map(|g| g.compact()).collect();
    let (read, damaged, used) = GameData::parse_all(&bytes);
    assert_eq!((read.len(), damaged, used), (all.len(), 0, bytes.len()));
    for (a, b) in all.iter().zip(&read) {
        same(a, b);
        assert_eq!(a.records(), b.records());
        assert_eq!(a.records().len(), a.positions() * RECORD_SIZE);
    }
}

/// A file cut anywhere (a machine that stopped) gives every whole game before the cut.
#[test]
fn a_cut_file_keeps_its_whole_games() {
    let all = games(43);
    let sizes: Vec<usize> = all.iter().map(|g| g.compact().len()).collect();
    let bytes: Vec<u8> = all.iter().flat_map(|g| g.compact()).collect();
    let mut rng = Rng(44);
    for _ in 0..200 {
        let cut = rng.below(bytes.len());
        let (mut whole, mut end) = (0, 0);
        while whole < sizes.len() && end + sizes[whole] <= cut {
            end += sizes[whole];
            whole += 1;
        }
        assert_eq!(GameData::complete_len(&bytes[..cut]), end, "cut at {cut}");
        assert_eq!(GameData::parse_all(&bytes[..cut]).0.len(), whole, "cut at {cut}");
    }
}

/// Damage to one game must not cost the others.
#[test]
fn a_damaged_game_is_left_out_alone() {
    let all = games(45);
    let mut bytes: Vec<u8> = all.iter().flat_map(|g| g.compact()).collect();
    let second = all[0].compact().len();
    bytes[second..second + 24].fill(0xFF); // the second game's start position
    let (read, damaged, _) = GameData::parse_all(&bytes);
    assert_eq!((read.len(), damaged), (all.len() - 1, 1));
    same(&read[0], &all[0]);
    same(read.last().unwrap(), all.last().unwrap());
}
