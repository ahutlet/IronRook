//! Standard notation: every legal move of a position reads differently.

use crate::common::{legal, pos, random_games};
use ironrook::san::{movetext, san};

#[test]
fn every_move_reads_differently() {
    random_games(31, 2, 80, |p, _, _| {
        let moves = legal(p);
        let mut names: Vec<String> = moves.iter().map(|&m| san(p, m)).collect();
        names.sort_unstable();
        for w in names.windows(2) {
            assert_ne!(w[0], w[1], "{}", p.to_fen());
        }
    });
}

#[test]
fn check_and_mate_signs() {
    random_games(32, 2, 80, |p, m, child| {
        let s = san(p, m);
        let want = match (child.in_check(), legal(child).is_empty()) {
            (true, true) => '#',
            (true, false) => '+',
            _ => ' ',
        };
        assert_eq!(s.ends_with(['+', '#']), want != ' ', "{} {s}", p.to_fen());
        assert!(want == ' ' || s.ends_with(want), "{} {s}", p.to_fen());
    });
}

#[test]
fn movetext_wraps_and_keeps_every_move() {
    let start = pos(ironrook::position::START_FEN);
    let (mut p, mut moves) = (start.clone(), Vec::new());
    let mut rng = crate::common::Rng(33);
    while moves.len() < 200 && !legal(&p).is_empty() {
        let l = legal(&p);
        let m = l[rng.below(l.len())];
        p.make(m);
        moves.push(m);
    }
    let text = movetext(&start, &moves, "*");
    assert!(text.lines().all(|l| l.len() <= 80));
    let words = text.split_whitespace().filter(|w| !w.ends_with('.') && *w != "*").count();
    assert_eq!(words, moves.len());
    assert!(text.ends_with('*'));
}
