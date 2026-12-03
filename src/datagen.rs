//! Self-play data generation: each thread plays games from short random
//! openings, searching a few thousand nodes a move, and appends every quiet
//! position (not in check, the chosen move not a capture or promotion, no mate
//! score) to the output file with its score and the game's result.
//!
//! ```text
//! ironrook datagen out=data/gen0.bin threads=10 nodes=5000 positions=200000000
//! ```
//!
//! Appends, so a stopped run can be restarted on the same file. Touch
//! `<out>.stop` to make every thread finish its game and exit.

use crate::data::{RECORD_SIZE, pack, set_result};
use crate::movegen::{MoveList, generate_all};
use crate::params::{P, get};
use crate::position::{Position, START_FEN};
use crate::search::{Limits, MATE_BOUND, Searcher, Shared};
use crate::types::*;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct Config {
    pub out: PathBuf,
    pub threads: usize,
    pub soft_nodes: u64,
    pub hard_nodes: u64,
    pub positions: u64,
    pub seed: u64,
    pub random_plies: usize,
    /// Share (0-100) of games whose opening moves are random but plausible
    /// (no material lost, within `plausible_margin` cp of the best by static
    /// eval) instead of uniformly random.
    pub plausible_pct: u64,
    pub plausible_margin: i32,
    /// Extra opening moves in plausible openings. With only a few plausible
    /// moves a ply, 8-9 of them made too few distinct openings: 37% of
    /// gen5v's games were exact copies (one opening was played 2,076 times).
    pub plausible_extra_plies: usize,
    /// Plausible openings start with this many uniformly random moves: the
    /// node jitter barely varies games (the node limit is only checked
    /// between iterations), so 5-10% of games were still exact copies.
    pub plausible_random_first: usize,
    /// Each game searches `soft_nodes` +- this many percent, chosen per game,
    /// so that a repeated opening still leads to a different game (with a
    /// fixed node count the search is deterministic).
    pub node_jitter_pct: u64,
    pub hash_mb: usize,
    /// Network to search with (None: the hand-written evaluation).
    pub net: Option<String>,
    /// Write whole games compactly (`format=games`, ~5x smaller; expand with
    /// `ironrook unpack`) instead of 32-byte records.
    pub games_format: bool,
}

impl Config {
    pub fn from_args(args: &[String]) -> Result<Config, String> {
        let mut c = Config {
            out: PathBuf::from("data/gen0.bin"),
            threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            soft_nodes: 5000,
            hard_nodes: 100_000,
            positions: 100_000_000,
            seed: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64,
            random_plies: 8,
            plausible_pct: 0,
            plausible_margin: 60,
            plausible_extra_plies: 4,
            plausible_random_first: 2,
            node_jitter_pct: 20,
            hash_mb: 16,
            net: None,
            games_format: false,
        };
        for a in args {
            let (k, v) = a.split_once('=').ok_or(format!("expected key=value, got {a}"))?;
            let num = || v.parse::<u64>().map_err(|e| format!("{k}: {e}"));
            match k {
                "out" => c.out = PathBuf::from(v),
                "threads" => c.threads = num()?.max(1) as usize,
                "nodes" => c.soft_nodes = num()?,
                "hard_nodes" => c.hard_nodes = num()?,
                "positions" => c.positions = num()?,
                "seed" => c.seed = num()?,
                "random_plies" => c.random_plies = num()? as usize,
                "plausible" => c.plausible_pct = num()?.min(100),
                "plausible_margin" => c.plausible_margin = num()? as i32,
                "plausible_extra" => c.plausible_extra_plies = num()? as usize,
                "plausible_random_first" => c.plausible_random_first = num()? as usize,
                "node_jitter" => c.node_jitter_pct = num()?.min(90),
                "hash" => c.hash_mb = num()? as usize,
                "net" => c.net = Some(v.to_string()),
                "format" => {
                    c.games_format = match v {
                        "games" => true,
                        "records" => false,
                        _ => return Err(format!("format must be games or records, got {v}")),
                    }
                }
                _ => return Err(format!("unknown option {k}")),
            }
        }
        Ok(c)
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[derive(Default)]
struct Stats {
    games: AtomicU64,
    positions: AtomicU64,
    white: AtomicU64,
    draws: AtomicU64,
    black: AtomicU64,
}

/// A game-ending repetition, by the rule the search applies to positions from
/// before its root: with `RepThreefold` on, the third occurrence (the real
/// rule); off, any repeat. Ending games on any repeat while the search only
/// counted threefold made it walk into repeats from won positions, so won
/// games were recorded as draws (61% draws instead of 33% for gen6g's first
/// 25 minutes).
fn repeated(game: &[u64], pos: &Position) -> bool {
    let n = game.len();
    let limit = (pos.halfmove as usize).min(n);
    let need = if get(P::RepThreefold) != 0 { 2 } else { 1 };
    (4..=limit).step_by(2).filter(|&d| game[n - d] == pos.hash).count() >= need
}

/// Score marking a move whose position is not a training position (in check,
/// a capture or promotion chosen, or a mate score).
pub const SKIP: i16 = i16::MIN;

/// One self-play game: where the search started, every move with its score
/// (white's view, or SKIP), and the result (white's view: 0, 1, 2).
#[derive(Clone)]
pub struct GameData {
    pub start: Position,
    pub moves: Vec<(Move, i16)>,
    pub result: u8,
}

/// Compact game layout: a 34-byte header (the start position as a record with
/// [28] = result, [29] = castling rights, [30..32] = en-passant square, 64 if
/// none; then u16 move count), then per move u16 move + i16 score.
const GAME_HEADER: usize = 34;

impl GameData {
    pub fn positions(&self) -> usize {
        self.moves.iter().filter(|&&(_, s)| s != SKIP).count()
    }

    /// The training records this game yields.
    pub fn records(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.positions() * RECORD_SIZE);
        let mut pos = self.start.clone();
        for &(m, score) in &self.moves {
            if score != SKIP {
                let mut rec = pack(&pos, score, m);
                set_result(&mut rec, self.result);
                out.extend_from_slice(&rec);
            }
            pos.make(m);
        }
        out
    }

    pub fn compact(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(GAME_HEADER + 4 * self.moves.len());
        let mut head = pack(&self.start, 0, Move::NULL);
        head[28] = self.result;
        head[29] = self.start.castling;
        head[30..32].copy_from_slice(&(self.start.ep as u16).to_le_bytes());
        out.extend_from_slice(&head);
        out.extend_from_slice(&(self.moves.len() as u16).to_le_bytes());
        for &(m, score) in &self.moves {
            out.extend_from_slice(&m.0.to_le_bytes());
            out.extend_from_slice(&score.to_le_bytes());
        }
        out
    }

    /// Length of the whole games at the start of `bytes` (a games file cut
    /// off mid-game, e.g. by a machine stopping, ends in a partial one).
    pub fn complete_len(bytes: &[u8]) -> usize {
        let mut i = 0;
        while i + GAME_HEADER <= bytes.len() {
            let n = u16::from_le_bytes([bytes[i + 32], bytes[i + 33]]) as usize;
            let end = i + GAME_HEADER + 4 * n;
            if end > bytes.len() {
                break;
            }
            i = end;
        }
        i
    }

    /// Reads games written by `compact`; stops at a truncated tail.
    pub fn parse_all(bytes: &[u8]) -> Vec<GameData> {
        let mut games = Vec::new();
        let mut i = 0;
        while i + GAME_HEADER <= bytes.len() {
            let head = &bytes[i..i + 32];
            let n = u16::from_le_bytes([bytes[i + 32], bytes[i + 33]]) as usize;
            let end = i + GAME_HEADER + 4 * n;
            if end > bytes.len() {
                break;
            }
            let rec = crate::data::unpack(head);
            let castling = head[29];
            let ep = u16::from_le_bytes([head[30], head[31]]) as usize;
            let mut fields: Vec<String> = rec.fen().split(' ').map(String::from).collect();
            fields[2] = [(1u8, 'K'), (2, 'Q'), (4, 'k'), (8, 'q')]
                .iter()
                .filter(|(b, _)| castling & b != 0)
                .map(|(_, c)| *c)
                .collect();
            if fields[2].is_empty() {
                fields[2] = "-".into();
            }
            fields[3] = if ep < 64 { square_name(ep) } else { "-".into() };
            let start = Position::from_fen(&fields.join(" ")).expect("game header position");
            let moves = bytes[i + GAME_HEADER..end]
                .chunks_exact(4)
                .map(|c| (Move(u16::from_le_bytes([c[0], c[1]])), i16::from_le_bytes([c[2], c[3]])))
                .collect();
            games.push(GameData { start, moves, result: head[28] });
            i = end;
        }
        games
    }
}

/// A random move among the reasonable ones: no material given away (SEE),
/// and the static evaluation afterwards within `margin` of the best.
fn plausible_move(pos: &Position, list: &MoveList, margin: i32, rng: &mut Rng) -> Move {
    let net = crate::nnue::current();
    let mut acc = crate::nnue::Accumulator::default();
    let mut scored: Vec<(Move, i32)> = Vec::with_capacity(list.len());
    for m in list.iter() {
        if !crate::search::see(pos, m, 0) {
            continue;
        }
        let mut child = pos.clone();
        child.make(m);
        let eval = match &net {
            Some(n) => {
                n.refresh(&child, &mut acc);
                -n.evaluate(&acc, &child)
            }
            None => -crate::eval::evaluate(&child),
        };
        scored.push((m, eval));
    }
    let Some(best) = scored.iter().map(|&(_, e)| e).max() else {
        return list.get(rng.below(list.len()));
    };
    let good: Vec<Move> = scored.iter().filter(|&&(_, e)| e >= best - margin).map(|&(m, _)| m).collect();
    good[rng.below(good.len())]
}

/// Plays one game, or None if the random opening was unusable.
fn play_game(cfg: &Config, rng: &mut Rng, searcher: &mut Searcher, shared: &Shared) -> Option<GameData> {
    let mut pos = Position::from_fen(START_FEN).unwrap();
    let mut game: Vec<u64> = Vec::with_capacity(512);
    let mut list;

    let plausible = (rng.next() % 100) < cfg.plausible_pct;
    let plies = cfg.random_plies + rng.below(2) + if plausible { cfg.plausible_extra_plies } else { 0 };
    for i in 0..plies {
        list = MoveList::new();
        generate_all(&pos, &mut list);
        if list.is_empty() {
            return None;
        }
        let m = if plausible && i >= cfg.plausible_random_first {
            plausible_move(&pos, &list, cfg.plausible_margin, rng)
        } else {
            list.get(rng.below(list.len()))
        };
        game.push(pos.hash);
        pos.make(m);
    }

    shared.tt.clear();
    searcher.clear();
    let j = cfg.soft_nodes * cfg.node_jitter_pct / 100;
    let soft = cfg.soft_nodes - j + rng.below(2 * j as usize + 1) as u64;
    let limits = Limits { soft_nodes: Some(soft), nodes: Some(cfg.hard_nodes), ..Default::default() };

    // Reject openings that are already decided.
    list = MoveList::new();
    generate_all(&pos, &mut list);
    if list.is_empty() {
        return None;
    }
    let first = searcher.go(&pos, &game, &limits, shared);
    if first.score.abs() > 1000 {
        return None;
    }

    let start = pos.clone();
    let mut moves: Vec<(Move, i16)> = Vec::with_capacity(256);
    let mut win_run = 0i32; // + white winning streak, - black
    let mut draw_run = 0;
    let mut ply = plies;
    let result: u8 = loop {
        list = MoveList::new();
        generate_all(&pos, &mut list);
        if list.is_empty() {
            break if pos.in_check() { if pos.stm == WHITE { 0 } else { 2 } } else { 1 };
        }
        if pos.halfmove >= 100 || pos.insufficient_material() || repeated(&game, &pos) || ply >= 500 {
            break 1;
        }
        let r = searcher.go(&pos, &game, &limits, shared);
        let white_score = if pos.stm == WHITE { r.score } else { -r.score };

        if white_score >= 2000 {
            win_run = win_run.max(0) + 1;
        } else if white_score <= -2000 {
            win_run = win_run.min(0) - 1;
        } else {
            win_run = 0;
        }
        if win_run >= 4 {
            break 2;
        }
        if win_run <= -4 {
            break 0;
        }
        if ply >= 80 && white_score.abs() <= 10 {
            draw_run += 1;
            if draw_run >= 10 {
                break 1;
            }
        } else {
            draw_run = 0;
        }

        let trainable = !pos.in_check() && !r.best.is_noisy() && r.score.abs() < MATE_BOUND;
        moves.push((r.best, if trainable { white_score as i16 } else { SKIP }));
        game.push(pos.hash);
        pos.make(r.best);
        ply += 1;
    };

    Some(GameData { start, moves, result })
}

pub fn run(cfg: Config) {
    crate::attacks::init();
    if let Some(net) = &cfg.net {
        crate::nnue::load_current(net).expect("load network");
    }
    let eval_name = match (&cfg.net, crate::nnue::current().is_some()) {
        (Some(n), true) => format!("NNUE {n}"),
        (None, true) => "embedded NNUE".to_string(),
        _ => "hand-written eval".to_string(),
    };
    if let Some(dir) = cfg.out.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if cfg.games_format {
        // Resuming after an abrupt stop: drop a partial last game, or the
        // games appended after it would be misread.
        if let Ok(bytes) = std::fs::read(&cfg.out) {
            let whole = GameData::complete_len(&bytes);
            if whole < bytes.len() {
                let f = OpenOptions::new().write(true).open(&cfg.out).expect("open output file");
                f.set_len(whole as u64).expect("trim a partial game");
                println!("datagen: trimmed a partial game ({} bytes) from the end of {}", bytes.len() - whole, cfg.out.display());
            }
        }
    }
    let file = OpenOptions::new().create(true).append(true).open(&cfg.out).expect("open output file");
    let existing = if cfg.games_format { 0 } else { file.metadata().map(|m| m.len()).unwrap_or(0) / RECORD_SIZE as u64 };
    let out = Mutex::new(file);
    let stop_file = PathBuf::from(format!("{}.stop", cfg.out.display()));
    let stats = Stats::default();
    stats.positions.store(existing, Relaxed);
    let done = AtomicBool::new(false);
    let start = Instant::now();
    println!(
        "datagen: {} threads, {} soft / {} hard nodes, {eval_name}, target {} positions ({} already in {}), seed {}",
        cfg.threads, cfg.soft_nodes, cfg.hard_nodes, cfg.positions, existing, cfg.out.display(), cfg.seed
    );

    std::thread::scope(|s| {
        for t in 0..cfg.threads {
            let (cfg, out, stats, done) = (&cfg, &out, &stats, &done);
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn_scoped(s, move || {
                    let mut rng = Rng(cfg.seed ^ (t as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
                    let shared = Shared::new(cfg.hash_mb);
                    let mut searcher = Box::new(Searcher::new());
                    searcher.print_info = false;
                    while !done.load(Relaxed) {
                        let Some(g) = play_game(cfg, &mut rng, &mut searcher, &shared) else {
                            continue;
                        };
                        let bytes = if cfg.games_format { g.compact() } else { g.records() };
                        out.lock().unwrap().write_all(&bytes).expect("write data");
                        stats.games.fetch_add(1, Relaxed);
                        [&stats.black, &stats.draws, &stats.white][g.result as usize].fetch_add(1, Relaxed);
                        let n = stats.positions.fetch_add(g.positions() as u64, Relaxed);
                        if n >= cfg.positions {
                            done.store(true, Relaxed);
                        }
                    }
                })
                .expect("spawn datagen thread");
        }

        // Progress, and the stop file.
        let mut last = (Instant::now(), stats.positions.load(Relaxed));
        while !done.load(Relaxed) {
            std::thread::sleep(Duration::from_secs(1));
            if stop_file.exists() {
                println!("stop file found; finishing games");
                done.store(true, Relaxed);
            }
            if last.0.elapsed() >= Duration::from_secs(60) || done.load(Relaxed) {
                let n = stats.positions.load(Relaxed);
                let g = stats.games.load(Relaxed).max(1);
                let rate = (n - last.1) as f64 / last.0.elapsed().as_secs_f64();
                println!(
                    "{:>7.1} min  {} positions  {:.0}/s  {} games  white {:.1}% draw {:.1}% black {:.1}%",
                    start.elapsed().as_secs_f64() / 60.0,
                    n,
                    rate,
                    g,
                    100.0 * stats.white.load(Relaxed) as f64 / g as f64,
                    100.0 * stats.draws.load(Relaxed) as f64 / g as f64,
                    100.0 * stats.black.load(Relaxed) as f64 / g as f64,
                );
                last = (Instant::now(), n);
            }
        }
    });
    let _ = std::fs::remove_file(&stop_file);
    println!("datagen finished: {} positions in {}", stats.positions.load(Relaxed), cfg.out.display());
}

/// `ironrook datastats <file>`: counts, results and a few sample positions.
pub fn stats(path: &str) {
    let bytes = std::fs::read(path).expect("read data file");
    let n = bytes.len() / RECORD_SIZE;
    let mut results = [0u64; 3];
    let mut abs_score = 0f64;
    for rec in bytes.chunks_exact(RECORD_SIZE) {
        let r = crate::data::unpack(rec);
        results[r.result.min(2) as usize] += 1;
        abs_score += (r.score as f64).abs();
    }
    println!("{n} positions ({} trailing bytes)", bytes.len() % RECORD_SIZE);
    if n == 0 {
        return;
    }
    let pct = |x: u64| 100.0 * x as f64 / n as f64;
    println!(
        "results (white's view): win {:.1}%  draw {:.1}%  loss {:.1}%   mean |score| {:.0} cp",
        pct(results[2]),
        pct(results[1]),
        pct(results[0]),
        abs_score / n as f64
    );
    for i in [0, n / 3, 2 * n / 3, n - 1] {
        let r = crate::data::unpack(&bytes[i * RECORD_SIZE..(i + 1) * RECORD_SIZE]);
        let fen = r.fen();
        let legal = Position::from_fen(&fen).is_ok();
        println!("#{i}: {fen}  score {} result {} move {} {}", r.score, r.result, r.best, if legal { "" } else { "(BAD FEN)" });
    }
}

/// `ironrook checknet <net> <check file>`: every line is `fen;eval` as the
/// trainer computed it with integer arithmetic; the engine must match exactly.
pub fn checknet(net_path: &str, check_path: &str) -> bool {
    crate::attacks::init();
    let net = match crate::nnue::Network::load(net_path) {
        Ok(n) => n,
        Err(e) => {
            println!("checknet: {e}");
            return false;
        }
    };
    let text = std::fs::read_to_string(check_path).expect("read check file");
    let (mut n, mut bad) = (0, 0);
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (fen, want) = line.rsplit_once(';').expect("fen;eval");
        let want: i32 = want.trim().parse().expect("eval");
        let pos = Position::from_fen(fen).expect("check FEN");
        let mut acc = crate::nnue::Accumulator::default();
        net.refresh(&pos, &mut acc);
        let got = net.evaluate(&acc, &pos);
        n += 1;
        if got != want {
            bad += 1;
            if bad <= 10 {
                println!("MISMATCH {fen}: engine {got}, trainer {want}");
            }
        }
    }
    println!("checknet: {n} positions, {bad} mismatches");
    bad == 0 && n > 0
}

/// `ironrook genbook out=book.epd count=10000 plies=8 nodes=20000 max=80 seed=1`:
/// random openings, kept only when a short search finds them balanced
/// (|score| <= max), without duplicates. One FEN per line.
pub fn genbook(args: &[String]) {
    crate::attacks::init();
    let (mut out, mut count, mut plies, mut nodes, mut max, mut seed) =
        ("book.epd".to_string(), 10_000usize, 8usize, 20_000u64, 80i32, 1u64);
    let mut margin: Option<i32> = None;
    for a in args {
        let (k, v) = a.split_once('=').expect("key=value");
        match k {
            "out" => out = v.to_string(),
            "count" => count = v.parse().expect("count"),
            "plies" => plies = v.parse().expect("plies"),
            "nodes" => nodes = v.parse().expect("nodes"),
            "max" => max = v.parse().expect("max"),
            "seed" => seed = v.parse().expect("seed"),
            "plausible_margin" => margin = Some(v.parse().expect("plausible_margin")),
            "net" => crate::nnue::load_current(v).expect("net"),
            _ => panic!("unknown option {k}"),
        }
    }
    let mut rng = Rng(seed);
    let shared = Shared::new(16);
    let mut searcher = Box::new(Searcher::new());
    searcher.print_info = false;
    let limits = Limits { soft_nodes: Some(nodes), nodes: Some(nodes * 10), ..Default::default() };
    let mut seen = std::collections::HashSet::new();
    let mut lines = Vec::with_capacity(count);
    let mut tried = 0u64;
    while lines.len() < count {
        tried += 1;
        let mut pos = Position::from_fen(START_FEN).unwrap();
        let mut ok = true;
        for _ in 0..plies {
            let mut list = MoveList::new();
            generate_all(&pos, &mut list);
            if list.is_empty() {
                ok = false;
                break;
            }
            let m = match margin {
                Some(mg) => plausible_move(&pos, &list, mg, &mut rng),
                None => list.get(rng.below(list.len())),
            };
            pos.make(m);
        }
        let mut list = MoveList::new();
        generate_all(&pos, &mut list);
        if !ok || list.is_empty() || !seen.insert(pos.hash) {
            continue;
        }
        shared.tt.clear();
        let r = searcher.go(&pos, &[], &limits, &shared);
        if r.score.abs() <= max {
            lines.push(pos.to_fen());
        }
    }
    std::fs::write(&out, lines.join("\n") + "\n").expect("write book");
    println!("{} openings written to {out} ({} tried)", lines.len(), tried);
}

/// `ironrook unpack <games file> <records file>`: expands compact games.
/// Exact duplicate games are written once (concatenate games files from
/// several machines first to drop copies across them too).
pub fn unpack_file(input: &str, output: &str) {
    crate::attacks::init();
    let bytes = std::fs::read(input).expect("read games file");
    let mut games = GameData::parse_all(&bytes);
    let total = games.len();
    let mut seen = std::collections::HashSet::new();
    games.retain(|g| {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        g.compact().hash(&mut h);
        seen.insert(h.finish())
    });
    println!("{} of {} games are exact duplicates; dropped", total - games.len(), total);
    // Written game by game: a big games file expands about 7x.
    let tmp = format!("{output}.part");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&tmp).expect("create output"));
    let mut written = 0usize;
    for g in &games {
        let r = g.records();
        out.write_all(&r).expect("write records");
        written += r.len();
    }
    out.flush().expect("flush records");
    drop(out);
    std::fs::rename(&tmp, output).expect("rename output");
    println!(
        "{} games, {} positions: {} bytes -> {} bytes ({:.1} bytes per position)",
        games.len(),
        written / RECORD_SIZE,
        bytes.len(),
        written,
        bytes.len() as f64 / (written / RECORD_SIZE).max(1) as f64
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Games end on the third occurrence of a position (with RepThreefold on,
    /// the default), not the second.
    #[test]
    fn game_repetition_is_threefold() {
        crate::attacks::init();
        let mut pos = Position::from_fen(START_FEN).unwrap();
        let mut game = Vec::new();
        let mut occurrences = 1;
        for (i, uci) in ["g1f3", "g8f6", "f3g1", "f6g8"].iter().cycle().take(8).enumerate() {
            let m = pos.parse_uci_move(uci).unwrap();
            game.push(pos.hash);
            pos.make(m);
            if i % 4 == 3 {
                occurrences += 1;
                assert_eq!(repeated(&game, &pos), occurrences >= 3, "start position seen {occurrences} times");
            } else {
                assert!(!repeated(&game, &pos));
            }
        }
    }

    /// Compact games must expand to exactly the records written directly.
    #[test]
    fn compact_round_trip() {
        crate::attacks::init();
        let cfg = Config::from_args(&["nodes=300".into(), "hard_nodes=3000".into(), "seed=5".into()]).unwrap();
        let shared = Shared::new(4);
        let mut searcher = Box::new(Searcher::new());
        searcher.print_info = false;
        let mut rng = Rng(42);
        let mut games = Vec::new();
        while games.len() < 4 {
            if let Some(g) = play_game(&cfg, &mut rng, &mut searcher, &shared) {
                games.push(g);
            }
        }
        let compact: Vec<u8> = games.iter().flat_map(|g| g.compact()).collect();
        assert_eq!(GameData::complete_len(&compact), compact.len());
        let first = games[0].compact().len();
        assert_eq!(GameData::complete_len(&compact[..first + 40]), first, "a cut-off second game is not counted");
        let parsed = GameData::parse_all(&compact);
        assert_eq!(parsed.len(), games.len());
        for (a, b) in games.iter().zip(&parsed) {
            assert_eq!(a.records(), b.records());
            assert!(a.positions() > 0);
        }
    }
}
