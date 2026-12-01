//! The UCI front end: reads commands on stdin, searches on a worker thread so
//! `stop` and `isready` are answered while it thinks.

use crate::movegen::divide;
use crate::position::{Position, START_FEN};
use crate::search::*;
use std::io::BufRead;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::thread::JoinHandle;
use std::time::Instant;

pub const NAME: &str = concat!("IronRook ", env!("CARGO_PKG_VERSION"));

pub struct Engine {
    pos: Position,
    /// Hashes of the positions before `pos` (for repetition draws).
    game: Vec<u64>,
    shared: Arc<Shared>,
    searcher: Option<Box<Searcher>>,
    worker: Option<JoinHandle<Box<Searcher>>>,
    hash_mb: usize,
    move_overhead: u64,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    pub fn new() -> Engine {
        Engine {
            pos: Position::default(),
            game: Vec::new(),
            shared: Arc::new(Shared::new(64)),
            searcher: Some(Box::new(Searcher::new())),
            worker: None,
            hash_mb: 64,
            move_overhead: 30,
        }
    }

    fn finish_search(&mut self) {
        if let Some(h) = self.worker.take() {
            self.shared.stop.store(true, Relaxed);
            self.searcher = Some(h.join().expect("search thread panicked"));
        }
    }

    fn set_position(&mut self, args: &[&str]) {
        let (fen, rest) = match args.first() {
            Some(&"startpos") => (START_FEN.to_string(), &args[1..]),
            Some(&"fen") => {
                let end = args.iter().position(|&a| a == "moves").unwrap_or(args.len());
                (args[1..end].join(" "), &args[end..])
            }
            _ => return,
        };
        let Ok(mut pos) = Position::from_fen(&fen) else {
            println!("info string bad fen: {fen}");
            return;
        };
        let mut game = Vec::new();
        if rest.first() == Some(&"moves") {
            for mv in &rest[1..] {
                match pos.parse_uci_move(mv) {
                    Some(m) => {
                        game.push(pos.hash);
                        pos.make(m);
                    }
                    None => {
                        println!("info string illegal move {mv}");
                        break;
                    }
                }
            }
        }
        self.pos = pos;
        self.game = game;
    }

    fn go(&mut self, args: &[&str]) {
        self.finish_search();
        let mut limits = Limits { move_overhead: self.move_overhead, ..Default::default() };
        let num = |i: usize| args.get(i + 1).and_then(|s| s.parse::<i64>().ok()).map(|v| v.max(0) as u64);
        let white = self.pos.stm == crate::types::WHITE;
        for (i, &a) in args.iter().enumerate() {
            match a {
                "wtime" if white => limits.time = num(i),
                "btime" if !white => limits.time = num(i),
                "winc" if white => limits.inc = num(i).unwrap_or(0),
                "binc" if !white => limits.inc = num(i).unwrap_or(0),
                "movestogo" => limits.movestogo = num(i).filter(|&v| v > 0),
                "depth" => limits.depth = num(i).map(|v| v as i32),
                "nodes" => limits.nodes = num(i),
                "movetime" => limits.movetime = num(i),
                "infinite" | "ponder" => limits.infinite = true,
                "perft" => {
                    self.perft(num(i).unwrap_or(1) as u32);
                    return;
                }
                _ => {}
            }
        }
        self.shared.stop.store(false, Relaxed);
        self.shared.tt.new_search();
        let mut searcher = self.searcher.take().expect("searcher present when idle");
        let (pos, game, shared) = (self.pos.clone(), self.game.clone(), self.shared.clone());
        let handle = std::thread::Builder::new()
            .name("search".into())
            .stack_size(64 << 20)
            .spawn(move || {
                searcher.print_info = true;
                let r = searcher.go(&pos, &game, &limits, &shared);
                println!("bestmove {}", r.best.to_uci());
                searcher
            })
            .expect("spawn search thread");
        self.worker = Some(handle);
    }

    fn perft(&self, depth: u32) {
        let t = Instant::now();
        let mut total = 0;
        for (m, n) in divide(&self.pos, depth) {
            println!("{m}: {n}");
            total += n;
        }
        let ms = t.elapsed().as_millis().max(1) as u64;
        println!("\nNodes searched: {total} ({} knps)", total / ms);
    }

    fn set_option(&mut self, args: &[&str]) {
        // setoption name <Name...> value <v>
        let vpos = args.iter().position(|&a| a == "value");
        let name = args[1..vpos.unwrap_or(args.len())].join(" ").to_lowercase();
        let value = vpos.map(|v| args[v + 1..].join(" ")).unwrap_or_default();
        self.finish_search();
        match name.as_str() {
            "hash" => {
                if let Ok(mb) = value.parse::<usize>() {
                    self.hash_mb = mb.clamp(1, 65_536);
                    self.shared = Arc::new(Shared::new(self.hash_mb));
                }
            }
            "move overhead" => {
                if let Ok(v) = value.parse() {
                    self.move_overhead = v;
                }
            }
            "threads" => {} // single-threaded for now; accepted so GUIs don't complain
            _ => println!("info string unknown option {name}"),
        }
    }

    /// Handles one line; returns false on `quit`.
    pub fn command(&mut self, line: &str) -> bool {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = tokens.first() else { return true };
        let args = &tokens[1..];
        match cmd {
            "uci" => {
                println!("id name {NAME}");
                println!("id author the IronRook authors");
                println!("option name Hash type spin default 64 min 1 max 65536");
                println!("option name Threads type spin default 1 min 1 max 1");
                println!("option name Move Overhead type spin default 30 min 0 max 5000");
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "ucinewgame" => {
                self.finish_search();
                self.shared.tt.clear();
                if let Some(s) = self.searcher.as_mut() {
                    s.clear();
                }
            }
            "position" => {
                self.finish_search();
                self.set_position(args);
            }
            "go" => self.go(args),
            "stop" => self.finish_search(),
            "setoption" => self.set_option(args),
            "quit" => {
                self.finish_search();
                return false;
            }
            "d" => println!("{}", self.pos),
            "eval" => println!("eval {} cp (side to move)", crate::eval::evaluate(&self.pos)),
            "perft" => {
                self.finish_search();
                self.perft(args.first().and_then(|s| s.parse().ok()).unwrap_or(1));
            }
            "bench" => {
                self.finish_search();
                crate::bench::run(args.first().and_then(|s| s.parse().ok()).unwrap_or(crate::bench::DEPTH));
            }
            _ => println!("info string unknown command {cmd}"),
        }
        true
    }
}

pub fn run() {
    let mut engine = Engine::new();
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if !engine.command(line.trim()) {
            return;
        }
    }
    engine.finish_search();
}
