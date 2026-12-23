//! What any search must do. `search_tests!(v2)` makes one test of each for a
//! test file: the default search and SearchV2 each have their own (settings
//! belong to the whole process).

use super::{Rng, fens, legal, pos};
use ironrook::position::Position;
use ironrook::search::{INF, Limits, MATE, MATE_BOUND, SearchResult, Searcher, Shared, go_smp};
use ironrook::types::Move;
use std::sync::atomic::Ordering::Relaxed;

pub struct Player {
    pub shared: Shared,
    pub s: Box<Searcher>,
}

impl Player {
    pub fn new() -> Player {
        ironrook::attacks::init();
        let mut s = Box::new(Searcher::new());
        s.print_info = false;
        Player { shared: Shared::new(8), s }
    }

    /// One move's search, as the UCI loop starts it: older entries of the
    /// hash table give way to this one's.
    pub fn go(&mut self, p: &Position, game: &[u64], limits: Limits) -> SearchResult {
        self.shared.tt.new_search();
        self.s.go(p, game, &limits, &self.shared)
    }

    pub fn depth(&mut self, fen: &str, depth: i32) -> SearchResult {
        self.go(&pos(fen), &[], Limits { depth: Some(depth), ..Default::default() })
    }
}

pub fn use_search(v2: bool) {
    assert!(ironrook::params::set("SearchV2", v2 as i32));
}

/// Can the side to move force mate in at most `n` of its moves? By trying everything.
fn mates_in(p: &Position, n: u32) -> bool {
    n > 0
        && legal(p).iter().any(|&m| {
            let mut c = p.clone();
            c.make(m);
            let replies = legal(&c);
            if replies.is_empty() {
                return c.in_check();
            }
            n > 1 && replies.iter().all(|&r| {
                let mut d = c.clone();
                d.make(r);
                mates_in(&d, n - 1)
            })
        })
}

pub fn finds_the_shortest_mate() {
    for (fen, n) in [
        ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 1),
        ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", 1),
        ("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", 2),
        ("kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1", 2),
        ("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", 3),
    ] {
        let p = pos(fen);
        assert!(mates_in(&p, n) && !mates_in(&p, n - 1), "{fen}: the test itself is wrong");
        let r = Player::new().depth(fen, 14);
        assert_eq!(r.score, MATE - (2 * n as i32 - 1), "{fen}: played {}", r.best.to_uci());
    }
}

/// A mate score is a promise: the shortest ones are checked by trying everything.
pub fn mate_scores_are_true() {
    let (mut rng, mut checked) = (Rng(61), 0);
    let mut e = Player::new();
    for fen in fens() {
        for _ in 0..3 {
            let mut p = pos(fen);
            for _ in 0..60 {
                let l = legal(&p);
                if l.is_empty() || p.halfmove >= 90 {
                    break;
                }
                let r = e.go(&p, &[], Limits { depth: Some(5), ..Default::default() });
                if r.score >= MATE - 3 {
                    let n = (MATE - r.score + 1) / 2;
                    assert!(mates_in(&p, n as u32), "{}: no mate in {n}", p.to_fen());
                    checked += 1;
                }
                p.make(l[rng.below(l.len())]);
            }
        }
    }
    assert!(checked >= 20, "only {checked} mates came up");
}

pub fn no_legal_move_scores() {
    for (fen, score) in [("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 0), ("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1", -MATE)] {
        let r = Player::new().depth(fen, 4);
        assert_eq!((r.best, r.score), (Move::NULL, score), "{fen}");
    }
}

pub fn dead_draws_score_zero() {
    // The only move takes the last piece; the fifty-move rule ends it whatever is played.
    for (fen, depths) in [("8/8/8/8/7B/8/r1k5/K7 w - - 0 1", 1..=6), ("7k/8/8/8/8/8/8/R3K3 w - - 99 80", 1..=6)] {
        for depth in depths {
            assert_eq!(Player::new().depth(fen, depth).score, 0, "{fen} depth {depth}");
        }
    }
}

/// The side that is losing takes a threefold repetition when the game allows one.
pub fn a_lost_side_takes_the_repetition() {
    let (mut p, mut game) = (pos("6k1/5ppp/8/8/8/8/5q1P/K7 b - - 0 1"), Vec::new());
    for m in ["g8f8", "a1b1", "f8g8", "b1a1", "g8f8", "a1b1", "f8g8"] {
        game.push(p.hash);
        p.make(p.parse_uci_move(m).unwrap_or_else(|| panic!("{m} in {}", p.to_fen())));
    }
    let r = Player::new().go(&p, &game, Limits { depth: Some(8), ..Default::default() });
    assert_eq!((r.best.to_uci().as_str(), r.score), ("b1a1", 0), "a queen down, but the third repetition is there");
    // Without the game before it there is nothing to repeat.
    let r = Player::new().go(&p, &[], Limits { depth: Some(8), ..Default::default() });
    assert!(r.score < -200, "score {}", r.score);
}

pub fn same_search_twice_is_the_same() {
    for fen in fens() {
        let (a, b) = (Player::new().depth(fen, 9), Player::new().depth(fen, 9));
        assert_eq!((a.best, a.score, a.nodes, &a.pv), (b.best, b.score, b.nodes, &b.pv), "{fen}");
    }
}

/// Clearing for a new game leaves nothing behind.
pub fn a_new_game_forgets_the_last() {
    let mut used = Player::new();
    for fen in fens() {
        used.shared.tt.clear();
        used.s.clear();
        let (a, b) = (used.depth(fen, 8), Player::new().depth(fen, 8));
        assert_eq!((a.best, a.score, a.nodes), (b.best, b.score, b.nodes), "{fen}");
    }
}

pub fn lines_are_legal_and_scores_in_range() {
    let mut e = Player::new();
    for fen in fens() {
        for depth in [1, 4, 10] {
            let r = e.depth(fen, depth);
            assert!(r.score.abs() < INF);
            let mut p = pos(fen);
            assert_eq!(r.best.is_null(), legal(&p).is_empty(), "{fen}");
            if !r.best.is_null() {
                assert_eq!(r.pv.first(), Some(&r.best), "{fen} depth {depth}");
            }
            for m in &r.pv {
                assert!(legal(&p).contains(m), "{fen} depth {depth}: {} in {}", m.to_uci(), p.to_fen());
                p.make(*m);
            }
        }
    }
}

pub fn limits_are_kept() {
    let start = pos(ironrook::position::START_FEN);
    let mut e = Player::new();
    for nodes in [1, 1000, 5000, 100_000] {
        let r = e.go(&start, &[], Limits { nodes: Some(nodes), ..Default::default() });
        assert!(r.nodes <= nodes + 1024, "{} nodes searched of {nodes}", r.nodes);
        assert!(legal(&start).contains(&r.best));
    }
    assert_eq!(e.depth(ironrook::position::START_FEN, 7).depth, 7);
    let t = std::time::Instant::now();
    e.go(&start, &[], Limits { movetime: Some(150), ..Default::default() });
    assert!((140..2000).contains(&t.elapsed().as_millis()), "150 ms took {:?}", t.elapsed());
    let only: Vec<Move> = ["a2a3", "h2h4"].iter().map(|m| start.parse_uci_move(m).unwrap()).collect();
    let r = e.go(&start, &[], Limits { depth: Some(7), searchmoves: only.clone(), ..Default::default() });
    assert!(only.contains(&r.best));
}

pub fn several_lines_are_distinct_and_in_order() {
    let mut e = Player::new();
    for fen in fens() {
        let n = legal(&pos(fen)).len();
        if n < 2 {
            continue;
        }
        let r = e.go(&pos(fen), &[], Limits { depth: Some(6), multipv: 4, ..Default::default() });
        assert_eq!(r.lines.len(), n.min(4), "{fen}");
        assert_eq!(r.lines[0].1, r.best, "{fen}");
        assert!(r.lines.windows(2).all(|w| w[0].0 >= w[1].0), "{fen}: {:?}", r.lines);
        let mut moves: Vec<u16> = r.lines.iter().map(|l| l.1.0).collect();
        moves.sort_unstable();
        moves.dedup();
        assert_eq!(moves.len(), r.lines.len(), "{fen}: a move shown twice");
    }
}

/// Whole games against itself, one searcher and table throughout, as in play.
pub fn plays_whole_games() {
    let (mut e, mut finished) = (Player::new(), 0);
    for (i, fen) in fens().into_iter().enumerate() {
        let (mut p, mut game) = (pos(fen), Vec::new());
        for _ in 0..160 {
            if legal(&p).is_empty() || p.halfmove >= 100 || p.insufficient_material() || game.iter().filter(|&&h| h == p.hash).count() >= 2 {
                finished += 1;
                break;
            }
            let r = e.go(&p, &game, Limits { nodes: Some(1500 + 100 * i as u64), ..Default::default() });
            assert!(legal(&p).contains(&r.best), "{} in {}", r.best.to_uci(), p.to_fen());
            game.push(p.hash);
            p.make(r.best);
        }
    }
    assert!(finished >= 20, "only {finished} games came to an end");
}

/// King and queen, and king and rook, against a bare king: mate within the
/// fifty-move rule. The built-in evaluation gives little guidance here (a
/// net does better), so one rook ending in six may slip.
pub fn wins_basic_endings() {
    let mates = |fen: &str| {
        let (mut e, mut p, mut game) = (Player::new(), pos(fen), Vec::new());
        while !legal(&p).is_empty() && p.halfmove < 100 && !p.insufficient_material() {
            let r = e.go(&p, &game, Limits { nodes: Some(30_000), ..Default::default() });
            game.push(p.hash);
            p.make(r.best);
        }
        legal(&p).is_empty() && p.in_check()
    };
    for fen in ["8/8/4k3/8/8/3QK3/8/8 w - - 0 1", "k7/8/8/3K4/8/8/8/7Q w - - 0 1", "8/8/8/3k4/8/8/8/KQ6 w - - 0 1"] {
        assert!(mates(fen), "{fen}");
    }
    let rook = ["8/8/4k3/8/8/4K3/3R4/8", "k7/8/8/3K4/8/8/8/7R", "8/8/8/3k4/8/8/8/KR6", "8/3k4/8/8/4R3/8/5K2/8", "8/8/2k5/8/8/8/6R1/6K1", "5k2/8/8/8/1R6/8/8/2K5"];
    let won = rook.iter().filter(|f| mates(&format!("{f} w - - 0 1"))).count();
    assert!(won >= 5, "king and rook: mate in only {won} of 6");
}

pub fn stops_when_told() {
    let e = Player::new();
    let (shared, mut s) = (e.shared, e.s);
    let start = pos(ironrook::position::START_FEN);
    std::thread::scope(|t| {
        t.spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(150));
            shared.stop.store(true, Relaxed);
        });
        let began = std::time::Instant::now();
        let r = s.go(&start, &[], &Limits { infinite: true, ..Default::default() }, &shared);
        assert!(began.elapsed().as_millis() < 3000);
        assert!(legal(&start).contains(&r.best));
    });
}

pub fn threads_share_the_work() {
    let shared = Shared::new(8);
    let mut team: Vec<Box<Searcher>> = (0..4).map(|_| Player::new().s).collect();
    for fen in fens() {
        let p = pos(fen);
        let r = go_smp(&mut team, &p, &[], &Limits { depth: Some(8), ..Default::default() }, &shared);
        assert_eq!(r.best.is_null(), legal(&p).is_empty(), "{fen}");
        assert!(r.best.is_null() || legal(&p).contains(&r.best), "{fen}: {}", r.best.to_uci());
    }
}

/// Clearly won and clearly lost positions score so, from both sides.
pub fn a_queen_up_is_winning() {
    let mut e = Player::new();
    let up = e.depth("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 8).score;
    let down = e.depth("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1", 8).score;
    assert!((400..MATE_BOUND).contains(&up), "{up}");
    assert!((-MATE_BOUND..-400).contains(&down), "{down}");
}

#[macro_export]
macro_rules! search_tests {
    ($v2:expr; $($name:ident)*) => { $(
        #[test]
        fn $name() {
            common::search::use_search($v2);
            common::search::$name();
        }
    )* };
    ($v2:expr) => {
        $crate::search_tests!($v2; finds_the_shortest_mate mate_scores_are_true no_legal_move_scores dead_draws_score_zero
            a_lost_side_takes_the_repetition same_search_twice_is_the_same a_new_game_forgets_the_last
            lines_are_legal_and_scores_in_range limits_are_kept several_lines_are_distinct_and_in_order plays_whole_games
            wins_basic_endings stops_when_told threads_share_the_work a_queen_up_is_winning);
    };
}
