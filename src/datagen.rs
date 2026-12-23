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

use crate::data::{RECORD_SIZE, TREE_SAMPLE, pack, set_ply, set_result};
use crate::movegen::{MoveList, generate_all, is_legal};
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
    /// Never play the same start position twice in one run (starts already
    /// in the output file count): repeated openings (the plausible ones
    /// converge) give exact duplicate games, which unpack drops, or
    /// near-duplicates. A repeat draws a new opening instead.
    pub unique_starts: bool,
    /// `shard=i/n`: play only openings whose first two moves are prefix
    /// number i (mod n) of the 400 possible ones (both drawn uniformly at
    /// random). Machines given different shards of the same n can never play
    /// the same opening: without it, 9.4% of gen17's games after unique_starts
    /// were exact copies, 98% of them of another machine's game. Off: the
    /// random draws are exactly as before.
    pub shard: Option<(usize, usize)>,
    pub hash_mb: usize,
    /// Win adjudication: |score| >= `win_score` for `win_plies` plies in a
    /// row (one side). Draw adjudication: from ply `draw_ply`, |score| <=
    /// `draw_score` for `draw_plies` plies in a row. On gen11's 85k games,
    /// 1000 / 6 would drop 14.2% of positions (clearly won tails) and change
    /// 0.10% of those games' results; 60 / 20 / 8 a further 2.6% (0.20%).
    pub win_score: i32,
    pub win_plies: i32,
    pub draw_ply: usize,
    pub draw_score: i32,
    pub draw_plies: i32,
    /// Network to search with (None: the hand-written evaluation).
    pub net: Option<String>,
    /// Write whole games compactly (`format=games`, ~5x smaller; expand with
    /// `ironrook unpack`) instead of 32-byte records.
    pub games_format: bool,
    /// Search-tree samples (`tree=N`, 0 off): about 1 in N trainable positions
    /// also branch off by 1-4 random legal moves; the position reached is
    /// searched like a game move and, if quiet, written as a record to
    /// `<out>.tree` with no game result (record ply byte 255).
    pub tree: u64,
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
            unique_starts: false,
            shard: None,
            hash_mb: 16,
            win_score: 2000,
            win_plies: 4,
            draw_ply: 80,
            draw_score: 10,
            draw_plies: 10,
            net: None,
            games_format: false,
            tree: 0,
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
                "unique_starts" => c.unique_starts = num()? != 0,
                "shard" => {
                    let (i, n) = v.split_once('/').ok_or("shard: expected i/n, e.g. shard=3/64")?;
                    let (i, n) = (i.parse::<usize>().map_err(|e| format!("shard: {e}"))?, n.parse::<usize>().map_err(|e| format!("shard: {e}"))?);
                    if n == 0 || n > 400 || i >= n {
                        return Err(format!("shard: need 0 <= i < n <= 400, got {v}"));
                    }
                    c.shard = (n > 1).then_some((i, n));
                }
                "hash" => c.hash_mb = num()? as usize,
                "win_score" => c.win_score = num()? as i32,
                "win_plies" => c.win_plies = num()?.max(1) as i32,
                "draw_ply" => c.draw_ply = num()? as usize,
                "draw_score" => c.draw_score = num()? as i32,
                "draw_plies" => c.draw_plies = num()?.max(1) as i32,
                "net" => c.net = Some(v.to_string()),
                "tree" => c.tree = num()?,
                "format" => {
                    c.games_format = match v {
                        "games" => true,
                        "records" => false,
                        _ => return Err(format!("format must be games or records, got {v}")),
                    }
                }
                // Any search parameter by its UCI name, e.g. SearchV2=1, so
                // datagen can try search settings without a new build.
                _ => {
                    let value = v.parse::<i32>().map_err(|e| format!("{k}: {e}"))?;
                    if !crate::params::set(k, value) {
                        return Err(format!("unknown option {k}"));
                    }
                }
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

    /// This generator after `n` more numbers.
    fn ahead(&self, n: u64) -> Rng {
        Rng(self.0.wrapping_add(n.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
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

/// Openings redrawn because their start was already played (unique_starts).
static REPEATS: AtomicU64 = AtomicU64::new(0);

/// A start position's key as it appears in a games file: the header bytes
/// without the result (board, side, counters, castling, en passant).
/// A fixed function (FNV-1a, then a SplitMix64 finish), the same on every
/// build, so keys could be shared between machines.
fn start_key(head: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in head[..28].iter().chain(&head[29..32]) {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01B3);
    }
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

fn start_key_of(pos: &Position) -> u64 {
    let mut head = pack(pos, 0, Move::NULL);
    head[29] = pos.castling;
    head[30..32].copy_from_slice(&(pos.ep as u16).to_le_bytes());
    start_key(&head)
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
    /// Search-tree sample records (`tree=N`), written apart from the game.
    pub tree: Vec<u8>,
}

/// Compact game layout: a 34-byte header (the start position as a record with
/// [28] = result, [29] = castling rights, [30..32] = en-passant square, 64 if
/// none; then u16 move count), then per move u16 move + i16 score.
const GAME_HEADER: usize = 34;

/// This many plies from the game's recorded start (which comes after the
/// random opening moves) are left out of training records:
/// `IRONROOK_SKIP_PLIES` (default 0). Opening positions repeat across games
/// and teach little.
fn skip_plies() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("IRONROOK_SKIP_PLIES").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

impl GameData {
    pub fn positions(&self) -> usize {
        self.moves.iter().filter(|&&(_, s)| s != SKIP).count()
    }

    /// How many training records this game yields.
    fn record_count(&self) -> usize {
        self.moves.iter().skip(skip_plies()).filter(|&&(_, s)| s != SKIP).count()
    }

    /// The training records this game yields.
    pub fn records(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.positions() * RECORD_SIZE);
        let mut pos = self.start.clone();
        for (ply, &(m, score)) in self.moves.iter().enumerate() {
            if score != SKIP && ply >= skip_plies() {
                let mut rec = pack(&pos, score, m);
                set_result(&mut rec, self.result);
                set_ply(&mut rec, ply);
                out.extend_from_slice(&rec);
            }
            pos.make(m);
        }
        out
    }

    /// The training records with tablebase labels (after `tb::init`): once
    /// the game reaches a position the tables cover, its result for every
    /// earlier position is the tables' verdict there (self-play often draws
    /// won endings), and each covered position gets its own verdict. Returns
    /// the records, whether the game's result changed, and how many records'
    /// labels differ from the played result.
    pub fn records_tb(&self) -> (Vec<u8>, bool, usize) {
        let maxp = crate::tb::max_pieces();
        let covered = |p: &Position| p.castling == 0 && p.occ().count_ones() as usize <= maxp;
        let mut entry = None;
        let mut pos = self.start.clone();
        for &(m, _) in &self.moves {
            if covered(&pos) {
                entry = tb_result(&pos);
                if entry.is_some() {
                    break;
                }
            }
            pos.make(m);
        }
        let base = entry.unwrap_or(self.result);
        let mut out = Vec::with_capacity(self.positions() * RECORD_SIZE);
        let mut changed = 0;
        let mut pos = self.start.clone();
        for (ply, &(m, score)) in self.moves.iter().enumerate() {
            if score != SKIP && ply >= skip_plies() {
                let label = if covered(&pos) { tb_result(&pos).unwrap_or(base) } else { base };
                changed += (label != self.result) as usize;
                let mut rec = pack(&pos, score, m);
                set_result(&mut rec, label);
                set_ply(&mut rec, ply);
                out.extend_from_slice(&rec);
            }
            pos.make(m);
        }
        (out, base != self.result, changed)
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

    /// The game written at `i` and where it ends, if it is one: a position
    /// that can be, and every move legal where it stands.
    fn parse_at(bytes: &[u8], i: usize) -> Option<(GameData, usize)> {
        let head = bytes.get(i..i + GAME_HEADER)?;
        let end = i + GAME_HEADER + 4 * u16::from_le_bytes([head[32], head[33]]) as usize;
        let moves = bytes.get(i + GAME_HEADER..end)?;
        let occ = u64::from_le_bytes(head[..8].try_into().unwrap());
        if occ.count_ones() > 32 || head[8..24].iter().any(|b| b & 7 > 5 || b >> 4 & 7 > 5) || head[24] > 1 || head[28] > 2 {
            return None;
        }
        let rec = crate::data::unpack(&head[..32]);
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
        let start = Position::from_fen(&fields.join(" ")).ok()?;
        let moves: Vec<(Move, i16)> = moves
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| (Move(u16::from_le_bytes([c[0], c[1]])), i16::from_le_bytes([c[2], c[3]])))
            .collect();
        let mut pos = start.clone();
        for &(m, _) in &moves {
            if !is_legal(&pos, m) {
                return None;
            }
            pos.make(m);
        }
        Some((GameData { start, moves, result: head[28], tree: Vec::new() }, end))
    }

    /// Reads games written by `compact`; stops at a truncated tail. Damaged
    /// games are left out; returns how many places were damaged, and how many
    /// bytes were read. After damage, reading goes on where the game's length
    /// says or, if that is wrong too, at the next place a real game starts.
    pub fn parse_all(bytes: &[u8]) -> (Vec<GameData>, usize, usize) {
        let mut games = Vec::new();
        let (mut i, mut damaged) = (0, 0);
        while i + GAME_HEADER <= bytes.len() {
            if let Some((g, end)) = Self::parse_at(bytes, i) {
                games.push(g);
                i = end;
                continue;
            }
            let end = i + GAME_HEADER + 4 * u16::from_le_bytes([bytes[i + 32], bytes[i + 33]]) as usize;
            let real = |&at: &usize| Self::parse_at(bytes, at).is_some_and(|(g, _)| !g.moves.is_empty());
            // Games have an even length, so they start at even distances.
            let next = Some(end).filter(real).or_else(|| (i + 2..bytes.len()).step_by(2).find(real));
            if next.is_none() && end > bytes.len() {
                break;
            }
            damaged += 1;
            i = next.unwrap_or(bytes.len());
        }
        (games, damaged, i)
    }

    /// Scored positions in the whole games at the start of `bytes`.
    fn count_positions(bytes: &[u8]) -> u64 {
        let (mut i, mut n) = (0, 0);
        while i + GAME_HEADER <= bytes.len() {
            let end = i + GAME_HEADER + 4 * u16::from_le_bytes([bytes[i + 32], bytes[i + 33]]) as usize;
            if end > bytes.len() {
                break;
            }
            n += bytes[i + GAME_HEADER..end].as_chunks::<4>().0.iter().filter(|c| i16::from_le_bytes([c[2], c[3]]) != SKIP).count() as u64;
            i = end;
        }
        n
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
fn play_game(cfg: &Config, rng: &mut Rng, searcher: &mut Searcher, shared: &Shared, starts: Option<&Mutex<std::collections::HashSet<u64>>>) -> Option<GameData> {
    let mut pos;
    let mut game: Vec<u64> = Vec::with_capacity(512);
    let mut list;

    let plausible = (rng.next() % 100) < cfg.plausible_pct;
    // With unique starts, a start already played is redrawn as an opening of
    // the same kind (plausible ones repeat; random ones almost never), so the
    // mix of kinds stays as configured. After many tries a repeat is kept.
    let mut tries = 0;
    let mut plies;
    'draw: loop {
        pos = Position::from_fen(START_FEN).unwrap();
        game.clear();
        plies = cfg.random_plies + rng.below(2) + if plausible { cfg.plausible_extra_plies } else { 0 };
        // The first two moves are always uniformly random under shard=: their
        // indices (20 x 20 = 400 prefixes from the start position) pick the shard.
        let mut prefix = 0;
        for i in 0..plies {
            list = MoveList::new();
            generate_all(&pos, &mut list);
            if list.is_empty() {
                return None;
            }
            let m = if plausible && i >= cfg.plausible_random_first && !(cfg.shard.is_some() && i < 2) {
                plausible_move(&pos, &list, cfg.plausible_margin, rng)
            } else {
                let k = rng.below(list.len());
                if i < 2 {
                    prefix = prefix * list.len() + k;
                }
                list.get(k)
            };
            game.push(pos.hash);
            pos.make(m);
            if let Some((s, n)) = cfg.shard
                && i == 1
                && prefix % n != s
            {
                continue 'draw;
            }
        }
        tries += 1;
        match starts {
            Some(s) if tries < 64 && !s.lock().unwrap().insert(start_key_of(&pos)) => {
                REPEATS.fetch_add(1, Relaxed);
            }
            _ => break,
        }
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
    let mut tree: Vec<u8> = Vec::new();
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

        if white_score >= cfg.win_score {
            win_run = win_run.max(0) + 1;
        } else if white_score <= -cfg.win_score {
            win_run = win_run.min(0) - 1;
        } else {
            win_run = 0;
        }
        if win_run >= cfg.win_plies {
            break 2;
        }
        if win_run <= -cfg.win_plies {
            break 0;
        }
        if ply >= cfg.draw_ply && white_score.abs() <= cfg.draw_score {
            draw_run += 1;
            if draw_run >= cfg.draw_plies {
                break 1;
            }
        } else {
            draw_run = 0;
        }

        let trainable = !pos.in_check() && !r.best.is_noisy() && r.score.abs() < MATE_BOUND;
        if trainable && cfg.tree > 0 && rng.below(cfg.tree as usize) == 0 {
            // A position off the game's path, as the search meets them: 1-4 random legal moves.
            let mut branch = pos.clone();
            let mut path = game.clone();
            for _ in 0..1 + rng.below(4) {
                let mut l = MoveList::new();
                generate_all(&branch, &mut l);
                if l.is_empty() {
                    break;
                }
                path.push(branch.hash);
                branch.make(l.get(rng.below(l.len())));
            }
            let mut l = MoveList::new();
            generate_all(&branch, &mut l);
            if !l.is_empty() && !branch.in_check() && branch.halfmove < 100 {
                let t = searcher.go(&branch, &path, &limits, shared);
                if !t.best.is_noisy() && t.score.abs() < MATE_BOUND {
                    let ws = if branch.stm == WHITE { t.score } else { -t.score };
                    let mut rec = pack(&branch, ws as i16, t.best);
                    rec[29] = TREE_SAMPLE;
                    tree.extend_from_slice(&rec);
                }
            }
        }
        moves.push((r.best, if trainable { white_score as i16 } else { SKIP }));
        game.push(pos.hash);
        pos.make(r.best);
        ply += 1;
    };

    Some(GameData { start, moves, result, tree })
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
    let mut known = std::collections::HashSet::new();
    let mut existing = 0;
    if cfg.games_format {
        // Resuming after an abrupt stop: drop a partial last game, or the
        // games appended after it would be misread.
        if let Ok(bytes) = std::fs::read(&cfg.out) {
            let whole = GameData::complete_len(&bytes);
            existing = GameData::count_positions(&bytes);
            if cfg.unique_starts {
                let mut i = 0;
                while i + GAME_HEADER <= whole {
                    known.insert(start_key(&bytes[i..i + 32]));
                    i += GAME_HEADER + 4 * u16::from_le_bytes([bytes[i + 32], bytes[i + 33]]) as usize;
                }
            }
            if whole < bytes.len() {
                let f = OpenOptions::new().write(true).open(&cfg.out).expect("open output file");
                f.set_len(whole as u64).expect("trim a partial game");
                println!("datagen: trimmed a partial game ({} bytes) from the end of {}", bytes.len() - whole, cfg.out.display());
            }
        }
    }
    let file = OpenOptions::new().create(true).append(true).open(&cfg.out).expect("open output file");
    if !cfg.games_format {
        existing = file.metadata().map(|m| m.len()).unwrap_or(0) / RECORD_SIZE as u64;
    }
    let out = Mutex::new(file);
    if cfg.unique_starts {
        println!("datagen: unique starts, {} already in {}", known.len(), cfg.out.display());
    }
    let starts = cfg.unique_starts.then(|| Mutex::new(known));
    let tree_out = (cfg.tree > 0).then(|| {
        let p = PathBuf::from(format!("{}.tree", cfg.out.display()));
        Mutex::new(OpenOptions::new().create(true).append(true).open(&p).expect("open tree sample file"))
    });
    let stop_file = PathBuf::from(format!("{}.stop", cfg.out.display()));
    let stats = Stats::default();
    stats.positions.store(existing, Relaxed);
    let done = AtomicBool::new(false);
    let start = Instant::now();
    println!(
        "datagen: {} threads, {} soft / {} hard nodes, {eval_name}, target {} positions ({} already in {}), seed {}",
        cfg.threads, cfg.soft_nodes, cfg.hard_nodes, cfg.positions, existing, cfg.out.display(), cfg.seed
    );
    println!(
        "adjudication: win at |score| >= {} for {} plies; draw from ply {} at |score| <= {} for {} plies",
        cfg.win_score, cfg.win_plies, cfg.draw_ply, cfg.draw_score, cfg.draw_plies
    );

    std::thread::scope(|s| {
        for t in 0..cfg.threads {
            let (cfg, out, stats, done, tree_out, starts) = (&cfg, &out, &stats, &done, &tree_out, starts.as_ref());
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn_scoped(s, move || {
                    let mut rng = Rng(cfg.seed ^ (t as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
                    let shared = Shared::new(cfg.hash_mb);
                    let mut searcher = Box::new(Searcher::new());
                    searcher.print_info = false;
                    while !done.load(Relaxed) {
                        let Some(g) = play_game(cfg, &mut rng, &mut searcher, &shared, starts) else {
                            continue;
                        };
                        let bytes = if cfg.games_format { g.compact() } else { g.records() };
                        out.lock().unwrap().write_all(&bytes).expect("write data");
                        if let Some(t) = tree_out.as_ref().filter(|_| !g.tree.is_empty()) {
                            t.lock().unwrap().write_all(&g.tree).expect("write tree samples");
                        }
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
                    "{:>7.1} min  {} positions  {:.0}/s  {} games  white {:.1}% draw {:.1}% black {:.1}%{}",
                    start.elapsed().as_secs_f64() / 60.0,
                    n,
                    rate,
                    g,
                    100.0 * stats.white.load(Relaxed) as f64 / g as f64,
                    100.0 * stats.draws.load(Relaxed) as f64 / g as f64,
                    100.0 * stats.black.load(Relaxed) as f64 / g as f64,
                    if cfg.unique_starts { format!("  repeated starts redrawn {}", REPEATS.load(Relaxed)) } else { String::new() },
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

/// The net's evaluation with accumulators built from nothing.
fn eval_afresh(net: &crate::nnue::Network, pos: &Position) -> i32 {
    let mut acc = crate::nnue::Accumulator::default();
    net.refresh(pos, &mut acc);
    if net.x.rows == 0 {
        return net.evaluate(&acc, pos);
    }
    for persp in [WHITE, BLACK] {
        let mut rows = Vec::new();
        net.x.active(pos, persp, acc.orient[persp].flip, &mut rows);
        let v = acc.v[persp].as_mut_ptr();
        // SAFETY: the accumulator holds MAX_HIDDEN lanes; in place is allowed.
        unsafe { net.combined_update(v, v, &[], &[], &rows, &[]) }
    }
    net.evaluate_combined(&acc, pos)
}

/// `ironrook checknet <net> <check file>`: every line is `fen;eval` as the
/// trainer (or the GPU code, for nets with extra inputs) computed it with
/// integer arithmetic; the engine must match exactly.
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
        let got = eval_afresh(&net, &pos);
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

/// `ironrook xcheck <checkpoint dir> <net> <val records> [n]`: for nets with
/// extra inputs (threats, pawn pairs, fifty-move buckets), whose features only
/// the engine computes (so `train/from_bullet.py --x` writes no .check file).
/// Evaluates the trainer's f32 checkpoint (`quantised.bin`, layout in
/// bullet/src/bin/threats.rs) in floating point with the trainer's forward pass
/// and the engine's own feature code, on `n` held-out records spread over the
/// file, and compares it with the exported net's integer evaluation from a full
/// rebuild. Quantisation error is a few centipawns; a wrong layout, row order or
/// orientation is hundreds. Also reports how much the extra rows move the float
/// evaluation, so a check on zero rows cannot pass unnoticed.
pub fn xcheck(ckpt: &str, net_path: &str, val_path: &str, n: usize) -> bool {
    use crate::nnue::{bucket, inputs_of, Network};
    crate::attacks::init();
    // The trainer's king buckets (bullet/src/bin/threats.rs layout64, train/ironrook.py
    // _kb16 / _kb32): kb16, or with 32 buckets each square of the mirrored half.
    const KB16: [u8; 32] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 12, 12, 13, 13, 14, 14, 15, 15, 14, 14, 15, 15];
    let net = match Network::load(net_path) {
        Ok(n) => n,
        Err(e) => {
            println!("xcheck: {e}");
            return false;
        }
    };
    let kb = net.kbuckets;
    let layout: [u8; 64] = std::array::from_fn(|sq| {
        let (r, f) = (sq / 8, sq % 8);
        let i = r * 4 + if f < 4 { f } else { 7 - f };
        if kb == 32 { i as u8 } else { KB16[i] }
    });
    if net.layout != layout {
        println!("xcheck: the net's king-bucket layout differs from the trainer's");
        return false;
    }
    if net.x.rows == 0 {
        println!("xcheck: this net has no extra inputs (use checknet)");
        return false;
    }
    let bytes = std::fs::read(format!("{ckpt}/quantised.bin")).expect("read quantised.bin");
    let w: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    const B: usize = 8;
    const L2: usize = 32;
    #[allow(non_snake_case)]
    let L1 = net.layers.as_ref().map_or(16, |l| l.l1);
    let dual = net.layers.as_ref().is_some_and(|l| l.dual);
    let (l2_in, l3_in) = if dual { (2 * L1, 2 * L1 + 2 * L2) } else { (L1, L2) };
    let (k, xr) = (768 * kb, net.x.rows);
    let fixed = B * L1 + B * L2 * l2_in + B * L2 + B * l3_in + B;
    let h = (w.len() - fixed) / (k + 1 + xr + B * L1);
    let mats = if net.mat.is_empty() { 0 } else { 768 * B };
    let used = k * h + h + xr * h + B * L1 * h + fixed + mats;
    if h != net.hidden || w.len() - used >= 16 {
        println!("xcheck: checkpoint has {} floats: hidden {h} vs the net's {} (extra rows {xr})", w.len(), net.hidden);
        return false;
    }
    let mut at = 0;
    let mut take = |len: usize| {
        let a = &w[at..at + len];
        at += len;
        a
    };
    let (ft_w, ft_b, x_w) = (take(k * h), take(h), take(xr * h));
    let (l1_w, l1_b, l2_w, l2_b, l3_w, l3_b) = (take(B * L1 * h), take(B * L1), take(B * L2 * l2_in), take(B * L2), take(B * l3_in), take(B));
    let mat_w = take(mats);
    let float_eval = |pos: &Position, with_x: bool| -> f64 {
        let mut x = vec![0f32; h];
        let b = bucket(pos.occ().count_ones(), B);
        let mut mat = 0f32;
        for (side, persp) in [pos.stm, pos.stm ^ 1].into_iter().enumerate() {
            let (mut psq, mut rows) = (Vec::new(), Vec::new());
            inputs_of(pos, &layout, true, &net.x, persp, &mut psq, &mut rows);
            let mut acc = ft_b.to_vec();
            for &f in &psq {
                if mats > 0 {
                    mat += mat_w[(f as usize % 768) * B + b] * if side == 0 { 0.5 } else { -0.5 };
                }
                for (a, &v) in acc.iter_mut().zip(&ft_w[f as usize * h..][..h]) {
                    *a += v;
                }
            }
            if with_x {
                for &r in &rows {
                    for (a, &v) in acc.iter_mut().zip(&x_w[r as usize * h..][..h]) {
                        *a += v;
                    }
                }
            }
            for j in 0..h / 2 {
                x[side * h / 2 + j] = acc[j].clamp(0.0, 1.0) * acc[j + h / 2].clamp(0.0, 1.0);
            }
        }
        if dual {
            // Squared and plain copies of each layer; the output reads both, plus the last L1 output unclipped.
            let z1: Vec<f32> = (0..L1).map(|o| l1_b[b * L1 + o] + l1_w[(b * L1 + o) * h..][..h].iter().zip(&x).map(|(a, c)| a * c).sum::<f32>()).collect();
            let h1: Vec<f32> = z1.iter().map(|v| v.clamp(0.0, 1.0).powi(2)).chain(z1.iter().map(|v| v.clamp(0.0, 1.0))).collect();
            let z2: Vec<f32> = (0..L2).map(|p| l2_b[b * L2 + p] + l2_w[(b * L2 + p) * l2_in..][..l2_in].iter().zip(&h1).map(|(a, c)| a * c).sum::<f32>()).collect();
            let h2 = z2.iter().map(|v| v.clamp(0.0, 1.0).powi(2)).chain(z2.iter().map(|v| v.clamp(0.0, 1.0)));
            let all: Vec<f32> = h1.iter().copied().chain(h2).collect();
            let out = l3_b[b] + l3_w[b * l3_in..][..l3_in].iter().zip(&all).map(|(a, c)| a * c).sum::<f32>() + z1[L1 - 1];
            return f64::from(out + mat) * 400.0;
        }
        let y1: Vec<f32> = (0..L1)
            .map(|o| (l1_b[b * L1 + o] + l1_w[(b * L1 + o) * h..][..h].iter().zip(&x).map(|(a, c)| a * c).sum::<f32>()).clamp(0.0, 1.0).powi(2))
            .collect();
        let y2: Vec<f32> = (0..L2)
            .map(|p| (l2_b[b * L2 + p] + l2_w[(b * L2 + p) * l2_in..][..l2_in].iter().zip(&y1).map(|(a, c)| a * c).sum::<f32>()).clamp(0.0, 1.0).powi(2))
            .collect();
        f64::from(mat + l3_b[b] + l3_w[b * L2..][..L2].iter().zip(&y2).map(|(a, c)| a * c).sum::<f32>()) * 400.0
    };
    let val = std::fs::read(val_path).expect("read val records");
    let total = val.len() / 32;
    let n = n.min(total).max(1);
    let (mut sum, mut sum_abs, mut max_abs, mut over, mut x_abs) = (0f64, 0f64, 0f64, 0usize, 0f64);
    // Least-squares fit engine = a * float + b, and the error on everyday evaluations.
    let (mut sx, mut sy, mut sxx, mut sxy, mut near, mut near_abs) = (0f64, 0f64, 0f64, 0f64, 0usize, 0f64);
    let mut worst: Vec<(f64, String, i32, f64)> = Vec::new();
    let mut dump = std::env::var("IRONROOK_XCHECK_DUMP").ok().map(|p| std::fs::File::create(p).expect("create dump"));
    for i in 0..n {
        let r = crate::data::unpack(&val[(i * total / n) * 32..][..32]);
        let pos = r.position();
        let want = float_eval(&pos, true);
        x_abs += (want - float_eval(&pos, false)).abs();
        let got = eval_afresh(&net, &pos);
        let d = f64::from(got) - want;
        let g = f64::from(got);
        (sx, sy, sxx, sxy) = (sx + want, sy + g, sxx + want * want, sxy + want * g);
        if want.abs() < 300.0 {
            near += 1;
            near_abs += d.abs();
        }
        sum += d;
        sum_abs += d.abs();
        max_abs = max_abs.max(d.abs());
        over += usize::from(d.abs() > 25.0);
        worst.push((d.abs(), pos.to_fen(), got, want));
        if let Some(f) = dump.as_mut() {
            use std::io::Write;
            writeln!(f, "{};{got};{want:.2}", pos.to_fen()).unwrap();
        }
    }
    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    let nf = n as f64;
    let slope = (nf * sxy - sx * sy) / (nf * sxx - sx * sx);
    let near_mean = near_abs / near.max(1) as f64;
    println!(
        "xcheck: {n} positions, engine - float: mean {:+.2} cp, mean |d| {:.2} ({near_mean:.2} within 300 cp), max |d| {max_abs:.1}, \
         {over} over 25 cp; fit engine = {slope:.4} x float {:+.2}; the extra rows move the float eval by {:.1} cp on average",
        sum / nf, sum_abs / nf, (sy - slope * sx) / nf, x_abs / nf
    );
    for (d, fen, got, want) in worst.iter().take(3) {
        println!("  worst: {fen}: engine {got}, float {want:.1} ({d:.1})");
    }
    // Rounding costs a few cp (2026-12-07, 2000 G1 validation records: plain
    // BG1-1024 float vs integer mean |d| 4.8, 15 over 25 cp; TG1-1024 at
    // superbatch 60 with 8-bit threat rows 8.0, 128 over 25 cp, fit slope
    // 1.003): noise growing with the evaluation. A layout, row-order or
    // orientation error moves the slope and the everyday error far more.
    // Zero extra rows would make the check moot.
    let ok = (slope - 1.0).abs() < 0.03 && near_mean < 8.0 && (over as f64) < nf * 0.1 && x_abs / nf > 1.0;
    println!("xcheck: {}", if ok { "OK" } else { "FAILED" });
    ok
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
    let (mut games, damaged, _) = GameData::parse_all(&bytes);
    if damaged > 0 {
        println!("{damaged} damaged games (not legal chess); left out");
    }
    let total = games.len();
    let mut seen = std::collections::HashSet::new();
    games.retain(|g| seen.insert(game_id(&g.compact())));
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

/// Tablebase verdict as a game result from white's view (0, 1, 2); wins
/// and losses the fifty-move rule turns into draws count as draws.
fn tb_result(pos: &Position) -> Option<u8> {
    let v = crate::tb::probe_wdl(pos)?;
    let r = if v >= 2 { 2 } else if v <= -2 { 0 } else { 1 };
    Some(if pos.stm == WHITE { r } else { 2 - r })
}

/// A game's identity: 128 bits from two keyed hashes of its compact bytes
/// (moves, scores and result), the same on every run and machine: it decides
/// which games are held out for validation, so it must never change.
fn game_id(compact: &[u8]) -> u128 {
    let one = |salt: u32| {
        let mut h = SipHash13::new();
        h.write(&salt.to_le_bytes());
        h.write(&(compact.len() as u64).to_le_bytes());
        h.write(compact);
        h.finish()
    };
    ((one(0x5bd1_e995) as u128) << 64) | one(0x2718_2818) as u128
}

/// SipHash-1-3 with a zero key: what Rust's `DefaultHasher` was when the
/// first nets' validation games were chosen. Its algorithm is not promised to
/// stay, so it is written out here.
struct SipHash13 {
    v: [u64; 4],
    /// Bytes waiting for a full word, and how many bytes came in all.
    tail: u64,
    len: usize,
}

impl SipHash13 {
    fn new() -> SipHash13 {
        SipHash13 { v: [0x736f_6d65_7073_6575, 0x646f_7261_6e64_6f6d, 0x6c79_6765_6e65_7261, 0x7465_6462_7974_6573], tail: 0, len: 0 }
    }

    #[inline(always)]
    fn round(v: &mut [u64; 4]) {
        v[0] = v[0].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(13) ^ v[0];
        v[0] = v[0].rotate_left(32);
        v[2] = v[2].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(16) ^ v[2];
        v[0] = v[0].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(21) ^ v[0];
        v[2] = v[2].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(17) ^ v[2];
        v[2] = v[2].rotate_left(32);
    }

    #[inline(always)]
    fn word(&mut self, m: u64) {
        self.v[3] ^= m;
        Self::round(&mut self.v);
        self.v[0] ^= m;
    }

    fn write(&mut self, mut b: &[u8]) {
        while !self.len.is_multiple_of(8) && !b.is_empty() {
            self.byte(b[0]);
            b = &b[1..];
        }
        let (words, rest) = b.as_chunks::<8>();
        for w in words {
            self.word(u64::from_le_bytes(*w));
        }
        self.len += 8 * words.len();
        for &x in rest {
            self.byte(x);
        }
    }

    fn byte(&mut self, x: u8) {
        self.tail |= (x as u64) << (8 * (self.len % 8));
        self.len += 1;
        if self.len.is_multiple_of(8) {
            let t = std::mem::take(&mut self.tail);
            self.word(t);
        }
    }

    fn finish(mut self) -> u64 {
        let last = (self.len as u64) << 56 | self.tail;
        self.word(last);
        self.v[2] ^= 0xff;
        for _ in 0..3 {
            Self::round(&mut self.v);
        }
        self.v[0] ^ self.v[1] ^ self.v[2] ^ self.v[3]
    }
}

/// The share of a list that each of `threads` threads gets: pieces of about
/// equal length, in order.
fn pieces<T>(list: &[T], threads: usize) -> std::slice::Chunks<'_, T> {
    list.chunks(list.len().div_ceil(threads.max(1)).max(1))
}

/// `parse_all` with each game's id, on several threads: the block is cut
/// where the games' lengths say one ends, and each thread checks its own
/// games. The last piece carries whatever follows the last whole game. Damage
/// anywhere can move those boundaries, so then the block is read again by one
/// thread: the result is always what one thread would give.
fn parse_with_ids(bytes: &[u8], threads: usize) -> (Vec<(GameData, u128)>, usize, usize) {
    let with_ids = |games: Vec<GameData>| games.into_iter().map(|g| { let id = game_id(&g.compact()); (g, id) }).collect::<Vec<_>>();
    let mut cuts = vec![0];
    let mut i = 0;
    while cuts.len() < threads && i + GAME_HEADER <= bytes.len() {
        let end = i + GAME_HEADER + 4 * u16::from_le_bytes([bytes[i + 32], bytes[i + 33]]) as usize;
        if end > bytes.len() {
            break;
        }
        i = end;
        if i >= bytes.len() / threads * cuts.len() {
            cuts.push(i);
        }
    }
    cuts.push(bytes.len());
    let parts: Vec<_> = std::thread::scope(|s| {
        let running: Vec<_> = cuts
            .windows(2)
            .map(|c| {
                let part = &bytes[c[0]..c[1]];
                s.spawn(move || {
                    let (games, bad, read) = GameData::parse_all(part);
                    (with_ids(games), bad, read)
                })
            })
            .collect();
        running.into_iter().map(|t| t.join().expect("parse thread")).collect()
    });
    let last = parts.len() - 1;
    if parts.iter().zip(cuts.windows(2)).take(last).any(|((_, bad, read), c)| *bad > 0 || *read != c[1] - c[0]) {
        let (games, bad, read) = GameData::parse_all(bytes);
        return (with_ids(games), bad, read);
    }
    let (bad, read) = (parts[last].1, cuts[last] + parts[last].2);
    (parts.into_iter().flat_map(|p| p.0).collect(), bad, read)
}

/// Shuffle buckets held in memory at once (one per thread, at most): a fixed
/// number, so that the same seed gives the same file on any machine.
const BUCKETS_AT_ONCE: usize = 8;

/// Shuffles each bucket file in memory and writes it to its place in `out`,
/// several at a time, removing it when written.
fn shuffle_buckets(names: &[String], out: &str, rng: &Rng, threads: usize) {
    let sizes: Vec<u64> = names.iter().map(|n| std::fs::metadata(n).expect("bucket").len()).collect();
    std::fs::File::create(out).expect("create train.bin");
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, BUCKETS_AT_ONCE) {
            s.spawn(|| {
                let mut w = OpenOptions::new().write(true).open(out).expect("open train.bin");
                loop {
                    let b = next.fetch_add(1, Relaxed);
                    let Some(name) = names.get(b) else { return };
                    // Where the buckets before this one end, and the random numbers they use.
                    let at: u64 = sizes[..b].iter().sum();
                    let mut rng = rng.ahead(sizes[..b].iter().map(|n| (n / RECORD_SIZE as u64).saturating_sub(1)).sum());
                    let mut buf = std::fs::read(name).expect("read bucket");
                    let (recs, rest) = buf.as_chunks_mut::<RECORD_SIZE>();
                    assert!(rest.is_empty(), "{name}: not a whole number of records");
                    for i in (1..recs.len()).rev() {
                        recs.swap(i, rng.below(i + 1));
                    }
                    std::io::Seek::seek(&mut w, std::io::SeekFrom::Start(at)).expect("seek in train.bin");
                    w.write_all(&buf).expect("write train.bin");
                    std::fs::remove_file(name).expect("remove bucket");
                }
            });
        }
    });
}

/// The decompressed size a zstd file's header states (`zstd <file>` writes it).
fn zstd_content_size(head: &[u8]) -> Option<u64> {
    if head.get(..4)? != [0x28, 0xb5, 0x2f, 0xfd] {
        return None;
    }
    let d = *head.get(4)? as usize;
    let single = d >> 5 & 1;
    // A window byte (unless a single segment), a dictionary id, then the size.
    let at = 5 + (1 - single) + [0, 1, 2, 4][d & 3];
    let n = [single, 2, 4, 8][d >> 6];
    let mut size = [0; 8];
    size[..n].copy_from_slice(head.get(at..at + n)?);
    let size = u64::from_le_bytes(size);
    match n {
        0 => None,
        2 => Some(size + 256),
        _ => Some(size),
    }
}

/// How many bytes of games a file holds, compressed or not.
fn games_len(path: &str) -> u64 {
    let mut file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    if !path.ends_with(".zst") {
        return file.metadata().expect("games file").len();
    }
    let mut head = Vec::new();
    std::io::Read::read_to_end(&mut std::io::Read::take(&mut file, 18), &mut head).expect("read games file");
    zstd_content_size(&head).unwrap_or_else(|| panic!("{path} does not state its decompressed size: decompress it first"))
}

/// A games file to read. A `.zst` file is read through the `zstd` command,
/// whose verdict on the file `finish` checks.
enum GamesFile {
    Plain(std::fs::File),
    Zstd(std::process::Child),
}

impl GamesFile {
    fn open(path: &str) -> GamesFile {
        if !path.ends_with(".zst") {
            return GamesFile::Plain(std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}")));
        }
        let zstd = std::process::Command::new("zstd").args(["-dcq", "--", path]).stdout(std::process::Stdio::piped()).spawn();
        GamesFile::Zstd(zstd.unwrap_or_else(|e| panic!("{path}: cannot run zstd: {e}")))
    }

    fn finish(self, path: &str) {
        if let GamesFile::Zstd(mut child) = self {
            let status = child.wait().expect("zstd");
            assert!(status.success(), "{path}: zstd could not decompress it ({status})");
        }
    }
}

impl std::io::Read for GamesFile {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            GamesFile::Plain(f) => f.read(buf),
            GamesFile::Zstd(child) => child.stdout.as_mut().expect("piped").read(buf),
        }
    }
}

/// What one thread makes of its share of a block's games.
#[derive(Default)]
struct Unpacked {
    /// Training records: one list, or one per shuffle bucket.
    train: Vec<Vec<u8>>,
    val: Vec<u8>,
    tb_games: usize,
    tb_records: usize,
}

/// `ironrook unpackall <out dir> <validation games per million> <games files...>`:
/// unpacks several games files together, dropping every game that already
/// appeared in any earlier file (generators on different machines repeat
/// games: 5% of G0's data), and puts each game in training or validation by
/// its hash, so a game is never in both and every run sees the same held-out
/// games. Writes `<out dir>/<name>.bin` per input and `<out dir>/val.bin`.
/// With `tb` (Syzygy WDL directories), labels come from the tablebases once a
/// game reaches them (`GameData::records_tb`).
///
/// With `shuffle = Some((mem_gb, seed))` the training records are written in
/// a uniformly random order to one `<out dir>/train.bin` instead of one file
/// per input: each record goes to one of k random bucket files as it is
/// unpacked (k chosen so that `BUCKETS_AT_ONCE` buckets fit in `mem_gb` with
/// room to spare), then each bucket is shuffled in memory, written to its
/// place and removed. Unpacked files otherwise keep each game's positions
/// together, which the trainer's reader only partly undoes. Disk use stays
/// about one copy of the records. `val.bin` is the same either way.
///
/// The files written do not depend on `threads`, nor on whether the inputs
/// are zstd-compressed (`.zst`, read through the `zstd` command).
pub fn unpack_all(out_dir: &str, val_ppm: u64, tb: Option<&str>, shuffle: Option<(f64, u64)>, threads: usize, inputs: &[String]) {
    let threads = threads.max(1);
    crate::attacks::init();
    if let Some(dirs) = tb {
        let (n, maxp) = crate::tb::init(dirs);
        assert!(n > 0, "no tablebases in {dirs}");
        println!("tablebase labels: {n} tables, up to {maxp} pieces");
    }
    let (mut tb_games, mut tb_records) = (0usize, 0usize);
    let with_tb = tb.is_some();
    std::fs::create_dir_all(out_dir).expect("create output directory");
    let mut seen: std::collections::HashSet<u128> = std::collections::HashSet::new();
    let val_tmp = format!("{out_dir}/val.bin.part");
    let mut val = std::io::BufWriter::new(std::fs::File::create(&val_tmp).expect("create val.bin"));
    let (mut val_games, mut val_pos, mut all_dups, mut all_games, mut all_pos) = (0usize, 0usize, 0usize, 0usize, 0usize);
    // Files are read in blocks of whole games, so memory stays bounded however
    // big an input is (a block's games and records need ~20 times its size).
    // IRONROOK_UNPACK_BLOCK (bytes) overrides the block size, for testing.
    let block = std::env::var("IRONROOK_UNPACK_BLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(64usize << 20);
    // Shuffle buckets: a games file spends at least 4 bytes on a position, so
    // its records take at most 8 times its size; buckets average ~70% of their
    // share of the memory for that bound, so the largest still fits.
    let mut buckets = shuffle.map(|(mem_gb, seed)| {
        let total_in: u64 = inputs.iter().map(|p| games_len(p)).sum();
        let mem = ((mem_gb * 1e9) as u64 / BUCKETS_AT_ONCE as u64).max(1 << 20);
        let k = (total_in * 8).div_ceil(mem * 7 / 10).max(1) as usize;
        let names: Vec<String> = (0..k).map(|i| format!("{out_dir}/train.bucket{i}")).collect();
        let files: Vec<_> = names
            .iter()
            .map(|n| std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(n).expect("create bucket")))
            .collect();
        println!("shuffling through {k} bucket files (seed {seed})");
        (names, files, Rng(seed ^ 0x5348_5546_464C_4521))
    });
    for input in inputs {
        let stem = std::path::Path::new(input.trim_end_matches(".zst")).file_stem().and_then(|s| s.to_str()).expect("input name").to_string();
        let tmp = format!("{out_dir}/{stem}.bin.part");
        let mut out = match buckets {
            None => Some(std::io::BufWriter::new(std::fs::File::create(&tmp).expect("create output"))),
            Some(_) => None,
        };
        let (mut dups, mut kept, mut pos, mut to_val, mut damaged) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut file = GamesFile::open(input);
        let (mut buf, mut eof, mut n_games, mut tail) = (Vec::with_capacity(block.min(1 << 30)), false, 0usize, 0usize);
        while !eof {
            let before = n_games;
            let want = block.saturating_sub(buf.len()).max(GAME_HEADER + 4 * 65536);
            let got = std::io::Read::read_to_end(&mut std::io::Read::take(&mut file, want as u64), &mut buf)
                .expect("read games file");
            eof = got < want;
            let (mut games, bad, read) = parse_with_ids(&buf, threads);
            damaged += bad;
            buf.drain(..read);
            tail = buf.len();
            n_games += games.len();
            games.retain(|(_, id)| seen.insert(*id));
            dups += n_games - before - games.len();
            // Which games are for validation, and how many training records
            // come before each thread's share: its bucket choices start there.
            let is_val = |id: u128| (id as u64) % 1_000_000 < val_ppm;
            let n_buckets = buckets.as_ref().map_or(1, |(_, files, _)| files.len());
            let mut done: Vec<Unpacked> = std::thread::scope(|s| {
                let mut start = 0;
                let running: Vec<_> = pieces(&games, threads)
                    .map(|share| {
                        let first = start;
                        let count: usize = share.iter().filter(|(_, id)| !is_val(*id)).map(|(g, _)| g.record_count()).sum();
                        start += count;
                        let mut rng = buckets.as_ref().map(|(_, _, rng)| rng.ahead(first as u64));
                        s.spawn(move || {
                            let mut u = Unpacked { train: vec![Vec::new(); n_buckets], ..Default::default() };
                            for (g, id) in share {
                                let r = if with_tb {
                                    let (r, changed, n) = g.records_tb();
                                    u.tb_games += changed as usize;
                                    u.tb_records += n;
                                    r
                                } else {
                                    g.records()
                                };
                                match &mut rng {
                                    _ if is_val(*id) => u.val.extend_from_slice(&r),
                                    None => u.train[0].extend_from_slice(&r),
                                    Some(rng) => r.as_chunks::<RECORD_SIZE>().0.iter().for_each(|rec| u.train[rng.below(n_buckets)].extend_from_slice(rec)),
                                }
                            }
                            assert_eq!(u.train.iter().map(Vec::len).sum::<usize>(), count * RECORD_SIZE, "records counted and written differ");
                            u
                        })
                    })
                    .collect();
                running.into_iter().map(|t| t.join().expect("unpack thread")).collect()
            });
            let new_val = games.iter().filter(|(_, id)| is_val(*id)).count();
            to_val += new_val;
            kept += games.len() - new_val;
            let written: usize = done.iter().flat_map(|u| &u.train).map(Vec::len).sum();
            pos += written / RECORD_SIZE;
            for u in &done {
                val.write_all(&u.val).expect("write val.bin");
                val_pos += u.val.len() / RECORD_SIZE;
                tb_games += u.tb_games;
                tb_records += u.tb_records;
            }
            match (&mut out, &mut buckets) {
                (Some(out), _) => done.iter().for_each(|u| out.write_all(&u.train[0]).expect("write records")),
                (None, Some((_, files, rng))) => {
                    *rng = rng.ahead((written / RECORD_SIZE) as u64);
                    // Each thread fills some of the bucket files, in the games' order.
                    let size = files.len().div_ceil(threads);
                    let done = &done;
                    std::thread::scope(|s| {
                        for (t, files) in files.chunks_mut(size).enumerate() {
                            s.spawn(move || {
                                for (b, f) in files.iter_mut().enumerate() {
                                    done.iter().for_each(|u| f.write_all(&u.train[t * size + b]).expect("write bucket"));
                                }
                            });
                        }
                    });
                }
                (None, None) => unreachable!(),
            }
            done.clear();
        }
        file.finish(input);
        if damaged > 0 {
            println!("{input}: {damaged} damaged games (not legal chess) left out");
        }
        if tail > 0 {
            println!("{input}: {tail} bytes of a partial game at the end ignored");
        }
        let dest = if let Some(mut out) = out {
            out.flush().expect("flush records");
            drop(out);
            std::fs::rename(&tmp, format!("{out_dir}/{stem}.bin")).expect("rename output");
            format!("{out_dir}/{stem}.bin")
        } else {
            "the shuffle buckets".to_string()
        };
        println!(
            "{input}: {n_games} games, {dups} duplicates of earlier games dropped, {to_val} to validation, {kept} games / {pos} positions to {dest}"
        );
        all_dups += dups;
        all_games += kept;
        all_pos += pos;
        val_games += to_val;
    }
    val.flush().expect("flush val.bin");
    drop(val);
    std::fs::rename(&val_tmp, format!("{out_dir}/val.bin")).expect("rename val.bin");
    if let Some((names, files, rng)) = buckets {
        for mut f in files {
            f.flush().expect("flush bucket");
        }
        drop(seen); // gigabytes, for a big set
        let part = format!("{out_dir}/train.bin.part");
        shuffle_buckets(&names, &part, &rng, threads);
        let got = std::fs::metadata(&part).expect("train.bin").len();
        assert_eq!(got, (all_pos * RECORD_SIZE) as u64, "train.bin has {got} bytes, expected {all_pos} records; left as {part}");
        std::fs::rename(&part, format!("{out_dir}/train.bin")).expect("rename train.bin");
        println!("{out_dir}/train.bin: {all_pos} positions in random order");
    }
    println!(
        "total: {all_games} training games ({all_pos} positions), {val_games} validation games ({val_pos} positions), {all_dups} duplicates dropped"
    );
    if tb.is_some() {
        println!("tablebases changed the result of {tb_games} games and the label of {tb_records} positions");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A start's key from a games file equals the key of the position the
    /// game started from (castling and en passant included).
    #[test]
    fn start_key_matches_the_file() {
        crate::attacks::init();
        for fen in [
            START_FEN,
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 7 30",
        ] {
            let start = Position::from_fen(fen).unwrap();
            let g = GameData { start: start.clone(), moves: vec![(Move::NULL, 0)], result: 2, tree: Vec::new() };
            let bytes = g.compact();
            assert_eq!(start_key(&bytes[..32]), start_key_of(&start), "{fen}");
            let mut other = g;
            other.result = 0;
            assert_eq!(start_key(&other.compact()[..32]), start_key_of(&start), "result is not part of the key");
        }
        let a = Position::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3").unwrap();
        let b = Position::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3").unwrap();
        assert_ne!(start_key_of(&a), start_key_of(&b), "en passant square counts");
    }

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

    /// Random legal games: enough of them, quickly, to unpack.
    fn random_games(n: usize, rng: &mut Rng) -> Vec<GameData> {
        let start = Position::from_fen(START_FEN).unwrap();
        (0..n)
            .map(|_| {
                let (mut pos, mut moves) = (start.clone(), Vec::new());
                for _ in 0..rng.below(80) {
                    let mut list = MoveList::new();
                    generate_all(&pos, &mut list);
                    if list.is_empty() {
                        break;
                    }
                    let m = list.iter().nth(rng.below(list.len())).unwrap();
                    moves.push((m, if rng.below(4) == 0 { SKIP } else { rng.below(600) as i16 - 300 }));
                    pos.make(m);
                }
                GameData { start: start.clone(), moves, result: rng.below(3) as u8, tree: Vec::new() }
            })
            .collect()
    }

    /// Several threads read a block exactly as one does, damaged or cut off
    /// anywhere.
    #[test]
    fn threads_read_the_same_games() {
        crate::attacks::init();
        let mut rng = Rng(9);
        let good: Vec<u8> = random_games(60, &mut rng).iter().flat_map(|g| g.compact()).collect();
        for case in 0..40 {
            let mut bytes = good.clone();
            for _ in 0..case % 4 {
                let at = rng.below(bytes.len());
                bytes[at] ^= 1 + rng.below(255) as u8;
            }
            if case % 5 == 4 {
                bytes.truncate(rng.below(good.len()));
            }
            let (games, damaged, read) = GameData::parse_all(&bytes);
            for threads in [1, 2, 7, 100] {
                let (got, d, r) = parse_with_ids(&bytes, threads);
                assert_eq!((got.len(), d, r), (games.len(), damaged, read), "case {case}, {threads} threads");
                for ((g, id), want) in got.iter().zip(&games) {
                    let want = want.compact();
                    assert!(g.compact() == want && *id == game_id(&want), "case {case}, {threads} threads");
                }
            }
        }
    }

    /// Sizes in the headers `zstd` 1.6.0 wrote for files of 5, 300, 70,000
    /// and 5,000,000,000 bytes, and for a pipe (which states none).
    #[test]
    fn zstd_headers_state_the_size() {
        let heads: [(&[u8], Option<u64>); 5] = [
            (&[0x28, 0xb5, 0x2f, 0xfd, 0x24, 0x05, 0x29], Some(5)),
            (&[0x28, 0xb5, 0x2f, 0xfd, 0x64, 0x2c, 0x00, 0x4d], Some(300)),
            (&[0x28, 0xb5, 0x2f, 0xfd, 0xa4, 0x70, 0x11, 0x01, 0x00, 0x55], Some(70_000)),
            (&[0x28, 0xb5, 0x2f, 0xfd, 0xc4, 0x48, 0x00, 0xf2, 0x05, 0x2a, 0x01, 0x00, 0x00, 0x00, 0x54], Some(5_000_000_000)),
            (&[0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x48, 0x4d, 0x00, 0x00], None),
        ];
        for (head, size) in heads {
            assert_eq!(zstd_content_size(head), size, "{head:02x?}");
            assert_eq!(zstd_content_size(&head[..5]), None, "cut off");
        }
        assert_eq!(zstd_content_size(b"not zstd at all"), None);
    }

    /// The files `unpack_all` writes do not depend on the number of threads,
    /// and the shuffled one holds the same records as the plain ones.
    #[test]
    fn threads_unpack_the_same_files() {
        let mut rng = Rng(10);
        crate::attacks::init();
        let dir = std::env::temp_dir().join(format!("ironrook-unpack-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut games = random_games(3000, &mut rng);
        games.extend_from_within(..200);
        let inputs: Vec<String> = games
            .chunks(1700)
            .enumerate()
            .map(|(i, part)| {
                let name = dir.join(format!("{i}.games")).to_str().unwrap().to_string();
                std::fs::write(&name, part.iter().flat_map(|g| g.compact()).collect::<Vec<u8>>()).unwrap();
                name
            })
            .collect();
        let unpack_from = |inputs: &[String], shuffle, threads: usize| {
            let out = dir.join(format!("out{threads}"));
            unpack_all(out.to_str().unwrap(), 50_000, None, shuffle, threads, inputs);
            let files: Vec<Vec<u8>> = ["val.bin", "train.bin", "0.bin", "1.bin"].iter().filter_map(|f| std::fs::read(out.join(f)).ok()).collect();
            std::fs::remove_dir_all(&out).unwrap();
            files
        };
        let unpack = |shuffle, threads| unpack_from(&inputs, shuffle, threads);
        let sorted = |bytes: &[u8]| {
            let mut recs = bytes.as_chunks::<RECORD_SIZE>().0.to_vec();
            recs.sort();
            recs
        };
        let plain = unpack(None, 1);
        // The least memory: several buckets.
        let shuffled = unpack(Some((0.0, 3)), 1);
        assert_eq!((plain.len(), shuffled.len()), (3, 2));
        for threads in [2, 5, 16] {
            assert!(unpack(None, threads) == plain, "{threads} threads");
            assert!(unpack(Some((0.0, 3)), threads) == shuffled, "{threads} threads, shuffled");
        }
        // Compressed inputs, where there is a zstd to make and read them.
        if std::process::Command::new("zstd").arg("-q").args(&inputs).status().is_ok_and(|s| s.success()) {
            let packed: Vec<String> = inputs.iter().map(|p| format!("{p}.zst")).collect();
            assert!(unpack_from(&packed, None, 3) == plain, "compressed");
            assert!(unpack_from(&packed, Some((0.0, 3)), 3) == shuffled, "compressed, shuffled");
        }
        assert!(!plain[0].is_empty() && plain[0] == shuffled[0], "the same validation games");
        let all = [&plain[1][..], &plain[2][..]].concat();
        assert!(shuffled[1] != all && sorted(&shuffled[1]) == sorted(&all), "the same records in another order");
        std::fs::remove_dir_all(&dir).unwrap();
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
            if let Some(g) = play_game(&cfg, &mut rng, &mut searcher, &shared, None) {
                games.push(g);
            }
        }
        let compact: Vec<u8> = games.iter().flat_map(|g| g.compact()).collect();
        assert_eq!(GameData::complete_len(&compact), compact.len());
        let first = games[0].compact().len();
        assert_eq!(GameData::complete_len(&compact[..first + 40]), first, "a cut-off second game is not counted");
        let (parsed, damaged, read) = GameData::parse_all(&compact);
        assert_eq!((parsed.len(), damaged, read), (games.len(), 0, compact.len()));
        let (cut, damaged, read) = GameData::parse_all(&compact[..first + 40]);
        assert_eq!((cut.len(), damaged, read), (1, 0, first), "nor read");
        assert_eq!(GameData::count_positions(&compact), games.iter().map(|g| g.positions() as u64).sum::<u64>());
        for (a, b) in games.iter().zip(&parsed) {
            assert_eq!(a.records(), b.records());
            assert!(a.positions() > 0);
        }
        // Damage inside the first game (its fifth move, then its start
        // position) costs that game only.
        // So does a wrong length, shorter or longer than the file.
        for (at, x) in [(GAME_HEADER + 4 * 4, 0x5a), (9, 0xff), (0, 0xff), (32, 1), (33, 0xff)] {
            let mut bad = compact.clone();
            bad[at] ^= x;
            let (parsed, damaged, read) = GameData::parse_all(&bad);
            assert_eq!((parsed.len(), damaged, read), (games.len() - 1, 1, bad.len()), "byte {at}");
        }
    }

    /// Games stay in training or validation for good (see `game_id`).
    #[test]
    fn game_ids_never_change() {
        let bytes: Vec<u8> = (0..=255).collect();
        for n in [0, 1, 7, 8, 9, 34, 100, 256] {
            let id = {
                use std::hash::{Hash, Hasher};
                let one = |salt: u32| {
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    salt.hash(&mut h);
                    bytes[..n].hash(&mut h);
                    h.finish() as u128
                };
                one(0x5bd1_e995) << 64 | one(0x2718_2818)
            };
            assert_eq!(game_id(&bytes[..n]), id, "{n} bytes");
        }
        assert_eq!(game_id(&bytes), GAME_ID_OF_0_TO_255);
    }
    const GAME_ID_OF_0_TO_255: u128 = 142273894672979561228130419752707057429;
}
