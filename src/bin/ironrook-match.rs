//! ironrook-match: plays two UCI engines against each other, for testing changes.
//!
//! ```text
//! ironrook-match a=./new b=./old a.EvalFile=net.nnue book=book.epd tc=10+0.1 games=2000 concurrency=8 sprt=0,5
//! ```
//!
//! Every opening is played twice with colours swapped (a "pair"). Moves are
//! checked for legality with IronRook's own move generator; clocks are
//! enforced; games are adjudicated when both engines agree the result is
//! clear. With `sprt=elo0,elo1` the match stops once the log-likelihood ratio
//! (GSPRT over pair scores, alpha = beta = 0.05) crosses a bound.
//!
//! Options: `a=`, `b=` engine paths; `a.<Option>=v` / `b.<Option>=v` UCI options
//! (Hash defaults to 16); `name_a=`, `name_b=`; `book=` (one FEN per line);
//! `tc=base+inc` in seconds, or `nodes=N` per move; `lag=ms` charged to the
//! mover's clock on every move on top of its thinking (network lag, as on
//! Lichess); `games=`; `concurrency=`;
//! `sprt=elo0,elo1`; `seed=`; `pgn=` file for finished games; `adjudicate=0`
//! to play every game to its end; `ponder=1` lets both engines think on the
//! opponent's time (as lichess-bot does: `go ponder` on the predicted reply,
//! then `ponderhit`, or `stop` and a new search; each game then keeps two
//! engines busy, so halve `concurrency`).
//!
//! One test on several machines: give each the same `seed=` and its own
//! `first=` (how many openings of the shuffled book to skip), and `minutes=` to
//! start no new pair after that long. Then `ironrook-match sum=<folder>
//! sprt=0,5` adds up the outputs saved there as `*.log`.
//!
//! An engine that crashes or gives no move in time loses that game and is
//! started afresh. The exit status is 1 when an engine cannot be started or
//! no game was played.

use ironrook::movegen::{MoveList, generate_all};
use ironrook::position::{Position, START_FEN};
use ironrook::types::*;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

#[derive(Clone)]
struct Spec {
    name: String,
    path: String,
    options: Vec<(String, String)>,
}

#[derive(Clone, Copy)]
enum Limit {
    Clock { base_ms: i64, inc_ms: i64, lag_ms: i64 },
    Nodes(u64),
}

struct Engine {
    spec: Spec,
    child: Child,
    stdin: ChildStdin,
    rx: mpsc::Receiver<String>,
}

impl Engine {
    fn start(spec: &Spec) -> Result<Engine, String> {
        let mut child = Command::new(&spec.path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("{}: {e}", spec.path))?;
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut e = Engine { spec: spec.clone(), child, stdin, rx };
        e.send("uci")?;
        let options = e.wait_for("uciok", Duration::from_secs(10))?;
        // Adjudication reads the scores: IronRook's are asked for raw (the
        // default is normalised), so results compare with earlier matches.
        const NORM: &str = "NormalizeScore";
        if options.iter().any(|l| l.starts_with(&format!("option name {NORM} ")))
            && !spec.options.iter().any(|(k, _)| k.eq_ignore_ascii_case(NORM))
        {
            e.send(&format!("setoption name {NORM} value false"))?;
        }
        for (k, v) in &spec.options {
            e.send(&format!("setoption name {k} value {v}"))?;
        }
        e.ready()?;
        Ok(e)
    }

    fn send(&mut self, s: &str) -> Result<(), String> {
        writeln!(self.stdin, "{s}").and_then(|_| self.stdin.flush()).map_err(|e| format!("{}: {e}", self.spec.name))
    }

    fn wait_for(&mut self, prefix: &str, timeout: Duration) -> Result<Vec<String>, String> {
        let deadline = Instant::now() + timeout;
        let mut lines = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.rx.recv_timeout(left) {
                Ok(l) => {
                    let done = l.starts_with(prefix);
                    lines.push(l);
                    if done {
                        return Ok(lines);
                    }
                }
                Err(_) => return Err(format!("{}: no '{prefix}'", self.spec.name)),
            }
        }
    }

    fn ready(&mut self) -> Result<(), String> {
        self.send("isready")?;
        self.wait_for("readyok", Duration::from_secs(30)).map(|_| ())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        std::thread::sleep(Duration::from_millis(20));
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The last `score` an engine reported, from the side to move's view.
fn last_score(lines: &[String]) -> Option<i32> {
    let mut score = None;
    for l in lines {
        let t: Vec<&str> = l.split_whitespace().collect();
        if let Some(i) = t.iter().position(|&w| w == "score") {
            match (t.get(i + 1), t.get(i + 2).and_then(|v| v.parse::<i32>().ok())) {
                (Some(&"cp"), Some(v)) => score = Some(v),
                (Some(&"mate"), Some(v)) => score = Some(if v > 0 { 30_000 - v } else { -30_000 - v }),
                _ => {}
            }
        }
    }
    score
}

const NO_MOVE: &str = "no move (timeout or crash)";

struct GameResult {
    /// Points for engine `a`: 1, 0.5 or 0.
    a_points: f64,
    reason: &'static str,
    pgn: String,
}

/// `adjudicate=0` plays every game to its end (as on Lichess); otherwise
/// games end early once both engines see ±10 pawns for 6 plies, or a dead
/// level score after move 40.
static ADJUDICATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static PONDER: AtomicBool = AtomicBool::new(false);
/// Ponder searches started, and how many the opponent's actual reply matched.
static PONDERS: AtomicUsize = AtomicUsize::new(0);
static PONDER_HITS: AtomicUsize = AtomicUsize::new(0);
/// How each engine used its clock, one entry a game (`clock_line`).
static CLOCKS: Mutex<[Vec<ClockUse>; 2]> = Mutex::new([Vec::new(), Vec::new()]);

/// One engine's clock in one game, in % of the time it started with.
#[derive(Clone, Copy, Default)]
struct ClockUse {
    /// After its 40th, 60th and 80th move, if the game got there.
    left: [Option<i64>; 3],
    lowest: i64,
    lost: bool,
}

/// "new 52 / 40 / 31% of its clock left after 40 / 60 / 80 moves, under 10% in
/// 3 of 50 games, lowest 6%, 0 losses on time".
fn clock_line(name: &str, games: &[ClockUse]) -> String {
    let median = |i: usize| {
        let mut at: Vec<i64> = games.iter().filter_map(|g| g.left[i]).collect();
        at.sort_unstable();
        at.get(at.len() / 2).map_or("-".to_string(), |v| v.to_string())
    };
    let left = [0, 1, 2].map(median).join(" / ");
    let lowest = games.iter().map(|g| g.lowest).min().unwrap_or(100);
    let low = games.iter().filter(|g| g.lowest < 10).count();
    format!("{name} {left}% of its clock left after 40 / 60 / 80 moves, under 10% in {low} of {} games, lowest {lowest}%, {} losses on time", games.len(), games.iter().filter(|g| g.lost).count())
}

fn play(engines: &mut [Engine; 2], a_is_white: bool, opening: &str, limit: Limit) -> Result<GameResult, (usize, String)> {
    let adjudicate = ADJUDICATE.load(std::sync::atomic::Ordering::Relaxed);
    for (i, e) in engines.iter_mut().enumerate() {
        e.send("ucinewgame").map_err(|m| (i, m))?;
        e.ready().map_err(|m| (i, m))?;
    }
    let start = Position::from_fen(opening).map_err(|m| (0, m))?;
    let mut pos = start.clone();
    let mut hashes: Vec<u64> = Vec::new();
    let mut moves: Vec<String> = Vec::new();
    let mut played: Vec<Move> = Vec::new();
    let mut clock = [0i64; 2];
    if let Limit::Clock { base_ms, .. } = limit {
        clock = [base_ms, base_ms];
    }
    let engine_for = |stm: usize| if (stm == WHITE) == a_is_white { 0 } else { 1 };
    let mut used = [ClockUse { lowest: 100, ..Default::default() }; 2];
    let mut own_moves = [0; 2];
    let (mut win_run, mut draw_run) = (0i32, 0);
    // The reply each engine is pondering on, while it thinks on the opponent's time.
    let mut pondering: [Option<String>; 2] = [None, None];
    let ponder = PONDER.load(Relaxed) && matches!(limit, Limit::Clock { .. });
    let go_cmd = |clock: &[i64; 2], e: usize, ponder: bool| -> String {
        let Limit::Clock { inc_ms, .. } = limit else { unreachable!() };
        let them = 1 - e;
        let (wt, bt) = if engine_for(WHITE) == e { (clock[e], clock[them]) } else { (clock[them], clock[e]) };
        format!("go{} wtime {wt} btime {bt} winc {inc_ms} binc {inc_ms}", if ponder { " ponder" } else { "" })
    };
    // White's points.
    let (white_points, reason): (f64, &'static str) = loop {
        let mut list = MoveList::new();
        generate_all(&pos, &mut list);
        if list.is_empty() {
            break if pos.in_check() { (if pos.stm == WHITE { 0.0 } else { 1.0 }, "checkmate") } else { (0.5, "stalemate") };
        }
        if pos.halfmove >= 100 {
            break (0.5, "fifty moves");
        }
        if pos.insufficient_material() {
            break (0.5, "insufficient material");
        }
        let reps = hashes.iter().rev().take(pos.halfmove as usize).filter(|&&h| h == pos.hash).count();
        if reps >= 2 {
            break (0.5, "repetition");
        }

        let e = engine_for(pos.stm);
        let them = 1 - e;
        let mut cmd = format!("position fen {opening}");
        if !moves.is_empty() {
            cmd += " moves ";
            cmd += &moves.join(" ");
        }
        let (go, timeout) = match limit {
            Limit::Clock { inc_ms, .. } => {
                let (wt, bt) = if engine_for(WHITE) == e { (clock[e], clock[them]) } else { (clock[them], clock[e]) };
                (format!("go wtime {wt} btime {bt} winc {inc_ms} binc {inc_ms}"), Duration::from_millis((clock[e] + inc_ms + 2000) as u64))
            }
            Limit::Nodes(n) => (format!("go nodes {n}"), Duration::from_secs(120)),
        };
        let mut t0 = Instant::now();
        let mut hit = false;
        if let Some(predicted) = pondering[e].take() {
            if moves.last() == Some(&predicted) {
                // The predicted reply was played: the clock starts now.
                t0 = Instant::now();
                engines[e].send("ponderhit").map_err(|m| (e, m))?;
                hit = true;
                PONDER_HITS.fetch_add(1, Relaxed);
            } else {
                engines[e].send("stop").map_err(|m| (e, m))?;
                engines[e].wait_for("bestmove", Duration::from_secs(10)).map_err(|m| (e, m))?;
                t0 = Instant::now();
            }
        }
        if !hit {
            engines[e].send(&cmd).map_err(|m| (e, m))?;
            engines[e].send(&go).map_err(|m| (e, m))?;
        }
        let lines = match engines[e].wait_for("bestmove", timeout) {
            Ok(l) => l,
            Err(_) => {
                let side = pos.stm;
                // Its answer may still come, so neither engine is used again.
                pondering = [None, None];
                break (if side == WHITE { 0.0 } else { 1.0 }, NO_MOVE);
            }
        };
        let elapsed = t0.elapsed().as_millis() as i64;
        if let Limit::Clock { base_ms, inc_ms, lag_ms } = limit {
            clock[e] -= elapsed + lag_ms;
            let left = 100 * clock[e].max(0) / base_ms.max(1);
            own_moves[e] += 1;
            used[e].lowest = used[e].lowest.min(left);
            if let Some(i) = [40, 60, 80].iter().position(|&n| n == own_moves[e]) {
                used[e].left[i] = Some(left);
            }
            if clock[e] < -50 {
                used[e].lost = true;
                break (if pos.stm == WHITE { 0.0 } else { 1.0 }, "time forfeit");
            }
            clock[e] = clock[e].max(0) + inc_ms;
        }
        let bm = lines.last().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("").to_string();
        let predicted = lines.last().and_then(|l| {
            let t: Vec<&str> = l.split_whitespace().collect();
            t.iter().position(|&w| w == "ponder").and_then(|i| t.get(i + 1)).map(|s| s.to_string())
        });
        let Some(m) = pos.parse_uci_move(&bm) else {
            break (if pos.stm == WHITE { 0.0 } else { 1.0 }, "illegal move");
        };

        // Adjudication: both engines' latest scores, from white's view.
        if let Some(s) = last_score(&lines) {
            let white_score = if pos.stm == WHITE { s } else { -s };
            if white_score.abs() >= 1000 {
                win_run = if white_score > 0 { win_run.max(0) + 1 } else { win_run.min(0) - 1 };
            } else {
                win_run = 0;
            }
            if moves.len() >= 80 && white_score.abs() <= 10 {
                draw_run += 1;
            } else {
                draw_run = 0;
            }
        }
        hashes.push(pos.hash);
        moves.push(bm);
        played.push(m);
        pos.make(m);
        // Think on the opponent's time about the reply the engine expects.
        if ponder && let Some(pm) = predicted.filter(|pm| pos.parse_uci_move(pm).is_some()) {
            engines[e].send(&format!("position fen {opening} moves {} {pm}", moves.join(" "))).map_err(|m| (e, m))?;
            engines[e].send(&go_cmd(&clock, e, true)).map_err(|m| (e, m))?;
            pondering[e] = Some(pm);
            PONDERS.fetch_add(1, Relaxed);
        }
        if adjudicate && win_run >= 6 {
            break (1.0, "adjudicated win");
        }
        if adjudicate && win_run <= -6 {
            break (0.0, "adjudicated win");
        }
        if adjudicate && draw_run >= 10 {
            break (0.5, "adjudicated draw");
        }
    };
    for (i, p) in pondering.iter().enumerate() {
        if p.is_some() {
            engines[i].send("stop").map_err(|m| (i, m))?;
            engines[i].wait_for("bestmove", Duration::from_secs(10)).map_err(|m| (i, m))?;
        }
    }
    if matches!(limit, Limit::Clock { .. }) {
        let mut all = CLOCKS.lock().unwrap();
        all[0].push(used[0]);
        all[1].push(used[1]);
    }
    let a_points = if a_is_white { white_points } else { 1.0 - white_points };
    let (wn, bn) = if a_is_white {
        (&engines[0].spec.name, &engines[1].spec.name)
    } else {
        (&engines[1].spec.name, &engines[0].spec.name)
    };
    let res = match white_points {
        x if x > 0.75 => "1-0",
        x if x < 0.25 => "0-1",
        _ => "1/2-1/2",
    };
    let pgn = format!(
        "[White \"{wn}\"]\n[Black \"{bn}\"]\n[Result \"{res}\"]\n[FEN \"{opening}\"]\n[SetUp \"1\"]\n[Termination \"{reason}\"]\n\n{}\n\n",
        ironrook::san::movetext(&start, &played, res)
    );
    Ok(GameResult { a_points, reason, pgn })
}

fn elo(score: f64) -> f64 {
    let s = score.clamp(1e-6, 1.0 - 1e-6);
    -400.0 * (1.0 / s - 1.0).log10()
}

fn logistic(elo: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-elo / 400.0))
}

#[derive(Default)]
struct Tally {
    pairs: [u64; 5], // pair score 0, 0.5, 1, 1.5, 2 for engine a
    w: u64,
    d: u64,
    l: u64,
    reasons: HashMap<String, u64>,
    /// The LLR when it first crossed a bound: the SPRT's decision. Pairs
    /// still being played then are counted in the totals but don't change it.
    decided: Option<f64>,
}

impl Tally {
    /// Adds the totals another match printed (its `final:` and `endings:` lines).
    fn add_log(&mut self, text: &str) -> Option<()> {
        let line = text.lines().rfind(|l| l.starts_with("final: games "))?;
        let after = |k: &str| line.split_once(k)?.1.trim_start().split(' ').next()?.parse::<u64>().ok();
        let (w, d, l) = (after(" W ")?, after(" D ")?, after(" L ")?);
        let pairs: Vec<u64> = line.split_once("pairs [")?.1.split(']').next()?.split(", ").map(|n| n.parse().ok()).collect::<Option<_>>()?;
        for (t, n) in self.pairs.iter_mut().zip(<[u64; 5]>::try_from(pairs).ok()?) {
            *t += n;
        }
        (self.w, self.d, self.l) = (self.w + w, self.d + d, self.l + l);
        for e in text.lines().rfind(|l| l.starts_with("endings: ")).map_or("", |l| &l[9..]).split(", ") {
            if let Some((reason, n)) = e.rsplit_once(' ') {
                *self.reasons.entry(reason.to_string()).or_default() += n.parse::<u64>().ok()?;
            }
        }
        Some(())
    }

    fn endings(&self) -> String {
        let mut reasons: Vec<_> = self.reasons.iter().collect();
        reasons.sort_by(|x, y| y.1.cmp(x.1));
        format!("endings: {}", reasons.iter().map(|(r, n)| format!("{r} {n}")).collect::<Vec<_>>().join(", "))
    }

    fn verdict(&self, (e0, e1): (f64, f64)) -> String {
        let llr = self.decided.unwrap_or_else(|| self.llr(e0, e1));
        format!(
            "SPRT [{e0}, {e1}]: {}{}",
            if llr >= 2.94 { "H1 accepted (a is better)" } else if llr <= -2.94 { "H0 accepted (not better)" } else { "inconclusive" },
            if self.decided.is_some() { format!(" (LLR {llr:.2} when it crossed; games in progress then were finished and counted above)") } else { String::new() }
        )
    }

    fn n_pairs(&self) -> u64 {
        self.pairs.iter().sum()
    }

    /// (mean per-game score, variance of the pair mean)
    fn stats(&self) -> (f64, f64) {
        let n = self.n_pairs() as f64;
        let vals = [0.0, 0.25, 0.5, 0.75, 1.0];
        let mean = self.pairs.iter().zip(vals).map(|(&c, v)| c as f64 * v).sum::<f64>() / n;
        let var = self.pairs.iter().zip(vals).map(|(&c, v)| c as f64 * (v - mean).powi(2)).sum::<f64>() / n;
        (mean, var)
    }

    fn llr(&self, elo0: f64, elo1: f64) -> f64 {
        let n = self.n_pairs() as f64;
        let (mean, var) = self.stats();
        if n < 2.0 || var <= 0.0 {
            return 0.0;
        }
        let (s0, s1) = (logistic(elo0), logistic(elo1));
        n * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * var)
    }

    fn line(&self, sprt: Option<(f64, f64)>) -> String {
        let n = self.n_pairs();
        if n == 0 {
            return "no games yet".into();
        }
        let (mean, var) = self.stats();
        let se = (var / n as f64).sqrt();
        let (lo, hi) = (elo(mean - 1.96 * se), elo(mean + 1.96 * se));
        let mut s = format!(
            "games {}  W {} D {} L {}  score {:.1}%  elo {:+.1} [{:+.1}, {:+.1}]  pairs {:?}",
            self.w + self.d + self.l,
            self.w,
            self.d,
            self.l,
            100.0 * mean,
            elo(mean),
            lo,
            hi,
            self.pairs
        );
        if let Some((e0, e1)) = sprt {
            s += &format!("  LLR {:.2} (-2.94, 2.94) [{e0}, {e1}]", self.llr(e0, e1));
        }
        s
    }
}

fn main() {
    ironrook::attacks::init();
    let mut a = Spec { name: "A".into(), path: String::new(), options: vec![("Hash".into(), "16".into())] };
    let mut b = Spec { name: "B".into(), path: String::new(), options: vec![("Hash".into(), "16".into())] };
    let (mut book, mut games, mut concurrency, mut seed) = (String::new(), 1000usize, 1usize, 1u64);
    let mut limit = Limit::Clock { base_ms: 10_000, inc_ms: 100, lag_ms: 0 };
    let mut lag = 0i64;
    let mut sprt: Option<(f64, f64)> = None;
    let mut pgn_path: Option<String> = None;
    let (mut first, mut minutes, mut sum) = (0usize, f64::INFINITY, None);
    for arg in std::env::args().skip(1) {
        let Some((k, v)) = arg.split_once('=') else {
            eprintln!("expected key=value, got {arg}");
            std::process::exit(2);
        };
        let set_opt = |spec: &mut Spec, name: &str| {
            spec.options.retain(|(n, _)| !n.eq_ignore_ascii_case(name));
            spec.options.push((name.to_string(), v.to_string()));
        };
        match k {
            "a" => a.path = v.into(),
            "b" => b.path = v.into(),
            "name_a" => a.name = v.into(),
            "name_b" => b.name = v.into(),
            "book" => book = v.into(),
            "games" => games = v.parse().expect("games"),
            "concurrency" => concurrency = v.parse().expect("concurrency"),
            "first" => first = v.parse().expect("first"),
            "minutes" => minutes = v.parse().expect("minutes"),
            "sum" => sum = Some(v.to_string()),
            "seed" => seed = v.parse().expect("seed"),
            "pgn" => pgn_path = Some(v.into()),
            "nodes" => limit = Limit::Nodes(v.parse().expect("nodes")),
            "lag" => lag = v.parse().expect("lag in ms"),
            "adjudicate" => ADJUDICATE.store(v != "0", std::sync::atomic::Ordering::Relaxed),
            "ponder" => PONDER.store(v != "0", Relaxed),
            "tc" => {
                let (base, inc) = v.split_once('+').unwrap_or((v, "0"));
                let ms = |s: &str| (s.parse::<f64>().expect("tc") * 1000.0).round() as i64;
                limit = Limit::Clock { base_ms: ms(base), inc_ms: ms(inc), lag_ms: 0 };
            }
            "sprt" => {
                let (e0, e1) = v.split_once(',').expect("sprt=elo0,elo1");
                sprt = Some((e0.parse().expect("elo0"), e1.parse().expect("elo1")));
            }
            _ if k.starts_with("a.") => set_opt(&mut a, &k[2..]),
            _ if k.starts_with("b.") => set_opt(&mut b, &k[2..]),
            _ => {
                eprintln!("unknown option {k}");
                std::process::exit(2);
            }
        }
    }
    if let Limit::Clock { lag_ms, .. } = &mut limit {
        *lag_ms = lag;
    }
    if let Some(dir) = sum {
        let (mut t, mut logs) = (Tally::default(), 0);
        for f in std::fs::read_dir(&dir).expect("read the folder of logs") {
            let f = f.expect("log").path();
            if f.extension().is_some_and(|e| e == "log") {
                if t.add_log(&std::fs::read_to_string(&f).expect("read log")).is_none() {
                    eprintln!("{}: no final result in it: left out", f.display());
                    continue;
                }
                logs += 1;
            }
        }
        println!("{logs} matches\nfinal: {}\n{}", t.line(sprt), t.endings());
        if let Some(bounds) = sprt {
            println!("{}", t.verdict(bounds));
        }
        std::process::exit(if t.n_pairs() == 0 { 1 } else { 0 });
    }
    if a.path.is_empty() || b.path.is_empty() {
        eprintln!("need a=<engine> and b=<engine>");
        std::process::exit(2);
    }
    let mut openings: Vec<String> = if book.is_empty() {
        vec![START_FEN.to_string()]
    } else {
        std::fs::read_to_string(&book)
            .expect("read book")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect()
    };
    for o in &openings {
        if let Err(e) = Position::from_fen(o) {
            eprintln!("{book}: {o}: {e}");
            std::process::exit(2);
        }
    }
    // Shuffle the book (seeded).
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for i in (1..openings.len()).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        openings.swap(i, (s % (i as u64 + 1)) as usize);
    }
    let pairs_total = games.div_ceil(2);
    println!(
        "{} vs {}: {} pairs, {} openings, concurrency {concurrency}, {}",
        a.name,
        b.name,
        pairs_total,
        openings.len(),
        match limit {
            Limit::Clock { base_ms, inc_ms, lag_ms } => {
                format!("tc {}+{} lag {lag_ms} ms{}", base_ms as f64 / 1000.0, inc_ms as f64 / 1000.0, if PONDER.load(Relaxed) { ", pondering" } else { "" })
            }
            Limit::Nodes(n) => format!("{n} nodes/move"),
        }
    );

    let names = [a.name.clone(), b.name.clone()];
    let tally = Arc::new(Mutex::new(Tally::default()));
    let next = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let cannot_start = Arc::new(AtomicBool::new(false));
    let pgn_file = pgn_path.map(|p| Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(p).expect("pgn file")));
    let pgn_file = Arc::new(pgn_file);
    let openings = Arc::new(openings);
    let started = Instant::now();

    let workers: Vec<_> = (0..concurrency)
        .map(|_| {
            let (a, b, tally, next, stop, openings, pgn_file, cannot_start) =
                (a.clone(), b.clone(), tally.clone(), next.clone(), stop.clone(), openings.clone(), pgn_file.clone(), cannot_start.clone());
            std::thread::spawn(move || {
                let mut engines: Option<[Engine; 2]> = None;
                while !stop.load(Relaxed) {
                    let i = next.fetch_add(1, Relaxed);
                    // Pairs under way when the time is up are finished and counted.
                    if i >= pairs_total || started.elapsed().as_secs_f64() >= 60.0 * minutes {
                        break;
                    }
                    let opening = &openings[(first + i) % openings.len()];
                    let mut pair = 0.0;
                    for a_white in [true, false] {
                        if engines.is_none() {
                            match (Engine::start(&a), Engine::start(&b)) {
                                (Ok(ea), Ok(eb)) => engines = Some([ea, eb]),
                                (Err(e), _) | (_, Err(e)) => {
                                    eprintln!("engine start failed: {e}");
                                    cannot_start.store(true, Relaxed);
                                    stop.store(true, Relaxed);
                                    return;
                                }
                            }
                        }
                        // An engine that is gone loses the game, so every game
                        // counts in its pair.
                        let r = play(engines.as_mut().unwrap(), a_white, opening, limit).unwrap_or_else(|(who, msg)| {
                            eprintln!("engine {} failed: {msg}", if who == 0 { "a" } else { "b" });
                            GameResult { a_points: who as f64, reason: NO_MOVE, pgn: String::new() }
                        });
                        if r.reason == NO_MOVE {
                            engines = None; // both start afresh
                        }
                        pair += r.a_points;
                        let mut t = tally.lock().unwrap();
                        match r.a_points {
                            x if x > 0.75 => t.w += 1,
                            x if x < 0.25 => t.l += 1,
                            _ => t.d += 1,
                        }
                        *t.reasons.entry(r.reason.to_string()).or_default() += 1;
                        drop(t);
                        if let Some(f) = pgn_file.as_ref() {
                            let _ = f.lock().unwrap().write_all(r.pgn.as_bytes());
                        }
                    }
                    let mut t = tally.lock().unwrap();
                    t.pairs[(pair * 2.0).round() as usize] += 1;
                    if let Some((e0, e1)) = sprt {
                        let llr = t.llr(e0, e1);
                        if !(-2.94..2.94).contains(&llr) {
                            stop.store(true, Relaxed);
                            t.decided.get_or_insert(llr);
                        }
                    }
                }
            })
        })
        .collect();

    let mut last_print = Instant::now();
    while workers.iter().any(|w| !w.is_finished()) {
        std::thread::sleep(Duration::from_millis(200));
        if last_print.elapsed() >= Duration::from_secs(30) {
            println!("[{:>5.1} min] {}", started.elapsed().as_secs_f64() / 60.0, tally.lock().unwrap().line(sprt));
            last_print = Instant::now();
        }
    }
    for w in workers {
        let _ = w.join();
    }
    let t = tally.lock().unwrap();
    println!("final: {}", t.line(sprt));
    println!("{}", t.endings());
    if PONDER.load(Relaxed) {
        let (n, h) = (PONDERS.load(Relaxed), PONDER_HITS.load(Relaxed));
        println!("pondering: {n} ponder searches, {h} hits ({:.0}%)", 100.0 * h as f64 / n.max(1) as f64);
    }
    let clocks = CLOCKS.lock().unwrap();
    if !clocks[0].is_empty() {
        println!("clock: {}", clock_line(&names[0], &clocks[0]));
        println!("clock: {}", clock_line(&names[1], &clocks[1]));
    }
    if let Some(bounds) = sprt {
        println!("{}", t.verdict(bounds));
    }
    if cannot_start.load(Relaxed) || t.n_pairs() == 0 {
        std::process::exit(1);
    }
}
