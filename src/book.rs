//! Opening book built from IronRook's own searches (no outside books).
//!
//! `ironrook makebook out=book.txt plies=8 width=3 nodes=2000000 margin=30 expand=100 threads=8`
//! walks the tree from the start position: every position is searched with
//! MultiPV `width`; the moves within `margin` cp of the best become its book
//! moves (weighted by score), and every move within `expand` cp of the best is
//! played to reach the next ply's positions, so that opponents' reasonable
//! replies are covered too.
//!
//! `mine=<nodes>` makes a book for the player instead: from White's and from
//! Black's side, one move for each of our positions, searched with that many
//! nodes (more than the engine gets in a game, or the book only makes it
//! weaker), and `nodes` with MultiPV `width` only to find the replies to expect.
//! `side=white` or `side=black` makes one half of it, and `first=<move>` sets
//! White's first move instead of searching it.
//!
//! Format: one line per position, `<hash hex> <uci>:<weight> ...  # <fen>`,
//! keyed by IronRook's own position hash. The engine loads it with the UCI
//! option `BookFile` and plays a book move at once, weighted at random.

use crate::movegen::{MoveList, generate_all};
use crate::position::{Position, START_FEN};
use crate::search::{Limits, Searcher, Shared};
use crate::types::*;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::Mutex;

pub struct Book {
    entries: HashMap<u64, Vec<(String, u32)>>,
}

impl Book {
    pub fn load(path: &str) -> Result<Book, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut entries = HashMap::new();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let mut parts = line.split_whitespace();
            let Some(hash) = parts.next() else { continue };
            let hash = u64::from_str_radix(hash, 16).map_err(|e| format!("bad hash {hash}: {e}"))?;
            let moves: Vec<(String, u32)> = parts
                .filter_map(|p| p.split_once(':'))
                .filter_map(|(m, w)| w.parse().ok().map(|w| (m.to_string(), w)))
                .collect();
            if !moves.is_empty() {
                entries.insert(hash, moves);
            }
        }
        Ok(Book { entries })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// A legal book move for `pos`, chosen at random by weight (`r` is any
    /// random number).
    pub fn probe(&self, pos: &Position, r: u64) -> Option<Move> {
        let moves: Vec<(Move, u32)> = self
            .entries
            .get(&pos.hash)?
            .iter()
            .filter_map(|(m, w)| pos.parse_uci_move(m).map(|m| (m, *w)))
            .collect();
        let total: u64 = moves.iter().map(|&(_, w)| w as u64).sum();
        if total == 0 {
            return None;
        }
        let mut x = r % total;
        for &(m, w) in &moves {
            if x < w as u64 {
                return Some(m);
            }
            x -= w as u64;
        }
        None
    }
}

/// Weight of a book move `d` cp worse than the best: 100 down to 10.
fn weight(d: i32) -> u32 {
    (100 - 3 * d).max(10) as u32
}

pub fn make_book(args: &[String]) {
    crate::attacks::init();
    let mut out = "book.txt".to_string();
    let (mut plies, mut width, mut nodes, mut margin, mut expand, mut threads) = (8usize, 3usize, 2_000_000u64, 30i32, 100i32, 1usize);
    let (mut mine, mut hash) = (0u64, 64usize);
    let (mut first, mut sides): (Option<String>, &[Option<usize>]) = (None, &[Some(WHITE), Some(BLACK)]);
    for a in args {
        let Some((k, v)) = a.split_once('=') else { continue };
        match k {
            "out" => out = v.to_string(),
            "plies" => plies = v.parse().expect("plies"),
            "width" => width = v.parse().expect("width"),
            "nodes" => nodes = v.parse().expect("nodes"),
            "margin" => margin = v.parse().expect("margin"),
            "expand" => expand = v.parse().expect("expand"),
            "threads" => threads = v.parse().expect("threads"),
            "mine" => mine = v.parse().expect("mine"),
            "hash" => hash = v.parse().expect("hash"),
            "first" => first = Some(v.to_string()),
            "side" => {
                sides = match v {
                    "white" => &[Some(WHITE)],
                    "black" => &[Some(BLACK)],
                    _ => panic!("side is white or black"),
                }
            }
            "net" => crate::nnue::load_current(v).expect("net"),
            _ => panic!("unknown makebook option {k}"),
        }
    }
    let start = Position::from_fen(START_FEN).expect("start position");
    // With `mine`, each position belongs to the book of one side.
    if mine == 0 {
        sides = &[None];
    }
    let first = first.map(|m| {
        assert!(mine > 0, "first= is for a player's book (mine=)");
        let mut list = MoveList::new();
        generate_all(&start, &mut list);
        list.iter().find(|x| x.to_uci() == m).expect("first: no such move")
    });
    let mut frontier: Vec<(Position, Vec<u64>, Option<usize>)> = sides.iter().map(|&us| (start.clone(), Vec::new(), us)).collect();
    let mut seen: HashSet<(u64, Option<usize>)> = HashSet::new();
    let file = Mutex::new(std::io::BufWriter::new(std::fs::File::create(&out).expect("create book")));
    let mut total = 0;
    for ply in 0..plies {
        frontier.retain(|(p, _, us)| seen.insert((p.hash, *us)));
        let work = Mutex::new(std::mem::take(&mut frontier));
        let next = Mutex::new(Vec::new());
        let n = work.lock().unwrap().len();
        let t0 = std::time::Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let shared = Shared::new(hash);
                    let mut searcher = Box::new(Searcher::new());
                    searcher.print_info = false;
                    let wide = Limits { nodes: Some(nodes), multipv: width, ..Default::default() };
                    let deep = Limits { nodes: Some(mine), ..Default::default() };
                    loop {
                        let Some((pos, game, us)) = work.lock().unwrap().pop() else { break };
                        let mut list = MoveList::new();
                        generate_all(&pos, &mut list);
                        if list.is_empty() {
                            continue;
                        }
                        shared.tt.clear();
                        searcher.clear();
                        let ours = us == Some(pos.stm);
                        let lines = if let (true, 0, Some(m)) = (ours, ply, first) {
                            vec![(0, m)]
                        } else {
                            let r = searcher.go(&pos, &game, if ours { &deep } else { &wide }, &shared);
                            if ours || r.lines.is_empty() { vec![(r.score, r.best)] } else { r.lines.clone() }
                        };
                        let best = lines.iter().map(|l| l.0).max().unwrap();
                        if us.is_none() || ours {
                            let book: Vec<String> = lines
                                .iter()
                                .filter(|l| l.0 >= best - margin)
                                .map(|&(sc, m)| format!("{}:{}", m.to_uci(), weight(best - sc)))
                                .collect();
                            writeln!(file.lock().unwrap(), "{:016x} {}  # {}", pos.hash, book.join(" "), pos.to_fen()).unwrap();
                        }
                        if ply + 1 < plies {
                            for &(sc, m) in lines.iter().filter(|l| l.0 >= best - expand) {
                                let mut child = pos.clone();
                                child.make(m);
                                let mut g = game.clone();
                                g.push(pos.hash);
                                next.lock().unwrap().push((child, g, us));
                                let _ = sc;
                            }
                        }
                    }
                });
            }
        });
        file.lock().unwrap().flush().unwrap();
        total += n;
        frontier = next.into_inner().unwrap();
        println!("ply {ply}: {n} positions searched in {:.0} s ({total} in all), {} next", t0.elapsed().as_secs_f64(), frontier.len());
    }
    file.lock().unwrap().flush().unwrap();
    println!("book: {total} positions -> {out}");
}
