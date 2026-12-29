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
    /// The last `position` could not be read: `go` must not search another one.
    bad_position: bool,
    /// Hashes of the positions before `pos` (for repetition draws).
    game: Vec<u64>,
    shared: Arc<Shared>,
    /// One per thread; searchers[0] is the main thread.
    searchers: Option<Vec<Box<Searcher>>>,
    worker: Option<JoinHandle<Vec<Box<Searcher>>>>,
    hash_mb: usize,
    move_overhead: u64,
    /// Contempt option (cp), used unless lichess-bot tells us the rating gap.
    contempt: i32,
    /// Our rating minus the opponent's (UCI_RatingAdv), when known.
    rating_adv: Option<i32>,
    /// The opponent's rating from UCI_Opponent ("BOT 2863 computer name", as
    /// lichess-bot sends it; it never sends UCI_RatingAdv) and our own
    /// (OwnRating, set in the bot's config; 0 = unknown).
    opp_rating: Option<i32>,
    own_rating: i32,
    /// Contempt per 100 rating points of advantage (cp) and its cap.
    contempt_scale: i32,
    contempt_max: i32,
    multipv: usize,
    show_wdl: bool,
    normalize_score: bool,
    /// Our own opening book (UCI option BookFile).
    book: Option<Arc<crate::book::Book>>,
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
            bad_position: false,
            game: Vec::new(),
            shared: Arc::new(Shared::new(64)),
            searchers: Some(vec![Box::new(Searcher::new())]),
            worker: None,
            hash_mb: 64,
            move_overhead: 30,
            contempt: 0,
            rating_adv: None,
            opp_rating: None,
            own_rating: 0,
            contempt_scale: 10,
            contempt_max: 30,
            multipv: 1,
            show_wdl: false,
            normalize_score: true,
            book: None,
        }
    }

    fn finish_search(&mut self) {
        if let Some(h) = self.worker.take() {
            self.shared.stop.store(true, Relaxed);
            self.searchers = Some(h.join().expect("search thread panicked"));
        }
    }

    /// Forgets everything learned from earlier searches.
    fn new_game(&mut self) {
        self.finish_search();
        self.shared.tt.clear();
        for s in self.searchers.iter_mut().flatten() {
            s.clear();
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
        let mut pos = match Position::from_fen(&fen) {
            Ok(p) => p,
            Err(e) => {
                println!("info string bad fen: {fen} ({e})");
                self.bad_position = true;
                return;
            }
        };
        self.bad_position = false;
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
        if self.bad_position {
            println!("info string no position to search: the last one could not be read");
            println!("bestmove 0000");
            return;
        }
        // Against a much weaker opponent a draw is a small loss; against a much
        // stronger one, a small gain.
        let adv = self.rating_adv.or(match (self.opp_rating, self.own_rating) {
            (Some(opp), own) if own > 0 => Some(own - opp),
            _ => None,
        });
        let contempt = match adv {
            Some(adv) => (adv * self.contempt_scale / 100).clamp(-20, self.contempt_max),
            None => self.contempt,
        };
        if contempt != 0 && self.pos.fullmove <= 1 {
            println!("info string contempt {contempt} cp (rating advantage {adv:?})");
        }
        let mut limits = Limits {
            move_overhead: self.move_overhead,
            contempt,
            multipv: self.multipv,
            show_wdl: self.show_wdl,
            normalize_score: self.normalize_score,
            ..Default::default()
        };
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
                "infinite" => limits.infinite = true,
                "mate" => limits.mate = num(i).map(|v| v.clamp(1, 100) as i32),
                "searchmoves" => limits.searchmoves = args[i + 1..].iter().map_while(|m| self.pos.parse_uci_move(m)).collect(),
                "ponder" => limits.ponder = true,
                "perft" => {
                    self.perft(num(i).unwrap_or(1) as u32);
                    return;
                }
                _ => {}
            }
        }
        self.shared.stop.store(false, Relaxed);
        self.shared.ponderhit.store(false, Relaxed);
        // A book move is played at once (when pondering, once the opponent's
        // move comes or the search is stopped: UCI forbids an earlier bestmove).
        if limits.depth.is_none() && limits.nodes.is_none() && !limits.infinite && limits.mate.is_none() && limits.searchmoves.is_empty() {
            let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
            let r = (seed ^ self.pos.hash).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11;
            if let Some(m) = self.book.as_ref().and_then(|b| b.probe(&self.pos, r)) {
                let searchers = self.searchers.take().expect("searchers present when idle");
                let (shared, ponder) = (self.shared.clone(), limits.ponder);
                let handle = std::thread::spawn(move || {
                    while ponder && !shared.stop.load(Relaxed) && !shared.ponderhit.load(Relaxed) {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    println!("info string book move");
                    println!("bestmove {}", m.to_uci());
                    searchers
                });
                self.worker = Some(handle);
                return;
            }
        }
        self.shared.tt.new_search();
        let mut searchers = self.searchers.take().expect("searchers present when idle");
        let (pos, game, shared) = (self.pos.clone(), self.game.clone(), self.shared.clone());
        let handle = std::thread::Builder::new()
            .name("search".into())
            .stack_size(64 << 20)
            .spawn(move || {
                searchers[0].print_info = true;
                let r = go_smp(&mut searchers, &pos, &game, &limits, &shared);
                match r.pv.get(1) {
                    Some(p) if r.pv[0] == r.best => println!("bestmove {} ponder {}", r.best.to_uci(), p.to_uci()),
                    _ => println!("bestmove {}", r.best.to_uci()),
                }
                searchers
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
        // setoption name <Name...> [value <v>]
        let vpos = args.iter().position(|&a| a == "value");
        let name = match args.first() {
            Some(&"name") => args[1..vpos.unwrap_or(args.len())].join(" ").to_lowercase(),
            _ => String::new(),
        };
        if name.is_empty() {
            println!("info string setoption needs: name <option> value <value>");
            return;
        }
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
            // Pondering is driven by `go ponder` / `ponderhit`; the option only
            // tells the GUI it may ponder.
            "ponder" => {}
            "uci_showwdl" => self.show_wdl = value.trim().eq_ignore_ascii_case("true"),
            "normalizescore" => self.normalize_score = value.trim().eq_ignore_ascii_case("true"),
            "multipv" => {
                if let Ok(v) = value.parse::<usize>() {
                    self.multipv = v.clamp(1, 256);
                }
            }
            "contempt" => {
                if let Ok(v) = value.parse::<i32>() {
                    self.contempt = v.clamp(-100, 100);
                }
            }
            "uci_ratingadv" => self.rating_adv = value.trim().parse().ok(),
            "uci_opponent" => {
                // "<title or none> <rating or none> <computer|human> <name>"
                self.opp_rating = value.split_whitespace().nth(1).and_then(|r| r.parse().ok());
                println!("info string opponent: {} (rating {:?})", value.trim(), self.opp_rating);
            }
            "ownrating" => self.own_rating = value.trim().parse::<i32>().unwrap_or(0).clamp(0, 4000),
            "contemptscale" => self.contempt_scale = value.trim().parse::<i32>().unwrap_or(10).clamp(0, 100),
            "contemptmax" => self.contempt_max = value.trim().parse::<i32>().unwrap_or(30).clamp(0, 100),
            "threads" => {
                if let Ok(n) = value.parse::<usize>() {
                    let n = n.clamp(1, 256);
                    let s = self.searchers.as_mut().expect("idle");
                    s.truncate(n);
                    while s.len() < n {
                        s.push(Box::new(Searcher::new()));
                    }
                }
            }
            "bookfile" => {
                let v = value.trim();
                if v.is_empty() || v == "<empty>" || v == "none" {
                    self.book = None;
                } else {
                    match crate::book::Book::load(v) {
                        Ok(b) => {
                            println!("info string book: {} positions from {v}", b.len());
                            self.book = Some(Arc::new(b));
                        }
                        Err(e) => println!("info string BookFile error: {e}"),
                    }
                }
            }
            "syzygypath" => {
                let v = value.trim();
                let v = if v == "<empty>" { "" } else { v };
                if !v.is_empty() || crate::tb::max_pieces() > 0 {
                    let (n, maxp) = crate::tb::init(v);
                    println!("info string tablebases: {n} tables, up to {maxp} pieces");
                }
            }
            "evalfile" => match crate::nnue::load_current(value.trim()) {
                Ok(()) => {
                    // Scores and histories learned with another evaluation do not fit this one.
                    self.new_game();
                    println!(
                        "info string eval: {}",
                        if crate::nnue::current().is_some() { format!("NNUE {}", value.trim()) } else { "hand-written".into() }
                    );
                }
                Err(e) => println!("info string EvalFile error: {e}"),
            },
            _ => {
                let known = value.trim().parse::<i32>().is_ok_and(|v| crate::params::set(&name, v));
                if !known {
                    println!("info string unknown option {name}");
                }
            }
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
                println!("option name Threads type spin default 1 min 1 max 256");
                println!("option name Move Overhead type spin default 30 min 0 max 5000");
                println!("option name Ponder type check default false");
                println!("option name MultiPV type spin default 1 min 1 max 256");
                println!("option name UCI_ShowWDL type check default false");
                println!("option name NormalizeScore type check default true");
                println!("option name Contempt type spin default 0 min -100 max 100");
                println!("option name UCI_Opponent type string default <empty>");
                println!("option name UCI_RatingAdv type spin default 0 min -10000 max 10000");
                println!("option name OwnRating type spin default 0 min 0 max 4000");
                if crate::params::list_all() {
                    println!("option name ContemptScale type spin default 10 min 0 max 100");
                    println!("option name ContemptMax type spin default 30 min 0 max 100");
                }
                for line in crate::params::uci_options() {
                    println!("{line}");
                }
                let default_net = if crate::nnue::has_embedded() { "<embedded>" } else { "none" };
                println!("option name EvalFile type string default {default_net}");
                println!("option name BookFile type string default <empty>");
                println!("option name SyzygyPath type string default <empty>");
                println!("uciok");
            }
            "isready" => {
                // Unpacks the built-in net now (0.2 s), not on the first move's clock.
                crate::nnue::current();
                println!("readyok");
            }
            "ucinewgame" => self.new_game(),
            "position" => {
                self.finish_search();
                self.set_position(args);
            }
            "go" => self.go(args),
            "stop" => self.finish_search(),
            "ponderhit" => self.shared.ponderhit.store(true, Relaxed),
            "setoption" => self.set_option(args),
            "quit" => {
                #[cfg(feature = "evalstats")]
                crate::search::print_evalstats();
                self.finish_search();
                return false;
            }
            "d" => println!("{}", self.pos),
            "eval" => {
                println!("hand-written eval {} cp (side to move)", crate::eval::evaluate(&self.pos));
                if let Some(net) = crate::nnue::current() {
                    let mut acc = crate::nnue::Accumulator::default();
                    net.refresh(&self.pos, &mut acc);
                    println!("NNUE eval {} cp (side to move)", net.evaluate(&acc, &self.pos));
                }
            }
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
