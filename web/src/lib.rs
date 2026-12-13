//! IronRook in the browser: a single-threaded engine behind a small C ABI,
//! compiled for wasm32-wasip1 and driven by a Web Worker (ironrook.dev's
//! /play page). Strings go in through `ir_alloc` buffers and come back as
//! NUL-terminated JSON owned by the engine (valid until the next call).
//! Search progress ("info ..." lines) goes to stdout, which the worker reads.
//!
//!   cargo build --release --target wasm32-wasip1   (in web/)

use std::cell::RefCell;

use ironrook::movegen::{MoveList, generate_all};
use ironrook::nnue::{Network, set_current};
use ironrook::position::{Position, START_FEN};
use ironrook::search::{Limits, MATE, Searcher, Shared, go_smp};
use ironrook::types::*;

struct State {
    pos: Position,
    /// Hashes of the positions before the current one (repetitions).
    game: Vec<u64>,
    searchers: Vec<Box<Searcher>>,
    shared: Shared,
    hash_mb: usize,
    out: Vec<u8>,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    STATE.with(|s| s.borrow_mut().as_mut().map(f))
}

/// Stores `json` as the reply and returns a pointer to it (NUL-terminated).
fn reply(st: &mut State, json: String) -> *const u8 {
    st.out = json.into_bytes();
    st.out.push(0);
    st.out.as_ptr()
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn input(ptr: *const u8, len: usize) -> String {
    // SAFETY: the caller passes a buffer it got from ir_alloc and filled with `len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    String::from_utf8_lossy(bytes).into_owned()
}

#[unsafe(no_mangle)]
pub extern "C" fn ir_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

#[unsafe(no_mangle)]
pub extern "C" fn ir_free(ptr: *mut u8, len: usize) {
    // SAFETY: `ptr` came from ir_alloc(len) and is not used again.
    unsafe { drop(Vec::from_raw_parts(ptr, 0, len.max(1))) };
}

/// Loads the network (bytes of an .nnue file) and sets up one searcher with a
/// `hash_mb` table. Returns 0 on success, 1 if the network was rejected.
#[unsafe(no_mangle)]
pub extern "C" fn ir_init(net_ptr: *const u8, net_len: usize, hash_mb: u32) -> i32 {
    // SAFETY: as in `input`.
    let bytes = unsafe { std::slice::from_raw_parts(net_ptr, net_len) };
    let net: Box<Network> = match Network::from_bytes(bytes) {
        Ok(n) => n,
        Err(_) => return 1,
    };
    set_current(Some(net));
    let mut s = Box::new(Searcher::new());
    s.print_info = true;
    STATE.with(|st| {
        *st.borrow_mut() = Some(State {
            pos: Position::from_fen(START_FEN).expect("start position"),
            game: Vec::new(),
            searchers: vec![s],
            shared: Shared::new(hash_mb.max(1) as usize),
            hash_mb: hash_mb.max(1) as usize,
            out: Vec::new(),
        })
    });
    0
}

/// Forgets the hash table and history (a new game).
#[unsafe(no_mangle)]
pub extern "C" fn ir_new_game() {
    with(|st| {
        st.shared = Shared::new(st.hash_mb);
        for s in &mut st.searchers {
            s.clear();
        }
    });
}

/// Sets the position: "startpos [moves ...]" or "fen <fen> [moves ...]".
/// Returns the state JSON (see `state_json`), or {"error": ...}.
#[unsafe(no_mangle)]
pub extern "C" fn ir_position(ptr: *const u8, len: usize) -> *const u8 {
    let cmd = input(ptr, len);
    with(|st| {
        let args: Vec<&str> = cmd.split_whitespace().collect();
        let (fen, rest) = match args.first() {
            Some(&"startpos") => (START_FEN.to_string(), &args[1..]),
            Some(&"fen") => {
                let end = args.iter().position(|&a| a == "moves").unwrap_or(args.len());
                (args[1..end].join(" "), &args[end..])
            }
            _ => return reply(st, "{\"error\":\"expected startpos or fen\"}".into()),
        };
        let mut pos = match Position::from_fen(&fen) {
            Ok(p) => p,
            Err(e) => return reply(st, format!("{{\"error\":\"bad FEN: {}\"}}", esc(&e))),
        };
        let mut game = Vec::new();
        if rest.first() == Some(&"moves") {
            for mv in &rest[1..] {
                match pos.parse_uci_move(mv) {
                    Some(m) if legal(&pos).contains(&m) => {
                        game.push(pos.hash);
                        pos.make(m);
                    }
                    _ => return reply(st, format!("{{\"error\":\"illegal move {}\"}}", esc(mv))),
                }
            }
        }
        st.pos = pos;
        st.game = game;
        let j = state_json(&st.pos, &st.game);
        reply(st, j)
    })
    .unwrap_or(std::ptr::null())
}

fn legal(pos: &Position) -> Vec<Move> {
    let mut list = MoveList::new();
    generate_all(pos, &mut list);
    list.iter().collect()
}

/// Standard algebraic notation of a legal move `m` in `pos`.
pub fn san(pos: &Position, m: Move) -> String {
    let flag = m.flag();
    let mut s = if flag == Move::KING_CASTLE {
        "O-O".to_string()
    } else if flag == Move::QUEEN_CASTLE {
        "O-O-O".to_string()
    } else {
        let uci = m.to_uci();
        let pt = piece_type(pos.board[m.from()]);
        let mut s = String::new();
        if pt != PAWN {
            s.push(b"PNBRQK"[pt] as char);
            let others: Vec<Move> = legal(pos)
                .into_iter()
                .filter(|o| o.to() == m.to() && o.from() != m.from() && piece_type(pos.board[o.from()]) == pt)
                .collect();
            if !others.is_empty() {
                let same_file = others.iter().any(|o| o.from() % 8 == m.from() % 8);
                let same_rank = others.iter().any(|o| o.from() / 8 == m.from() / 8);
                if !same_file {
                    s.push_str(&uci[0..1]);
                } else if !same_rank {
                    s.push_str(&uci[1..2]);
                } else {
                    s.push_str(&uci[0..2]);
                }
            }
        }
        if m.is_capture() {
            if pt == PAWN {
                s.push_str(&uci[0..1]);
            }
            s.push('x');
        }
        s.push_str(&uci[2..4]);
        if m.is_promo() {
            s.push('=');
            s.push(b"NBRQ"[m.promo_piece() - KNIGHT] as char);
        }
        s
    };
    let mut next = pos.clone();
    next.make(m);
    if next.in_check() {
        s.push(if legal(&next).is_empty() { '#' } else { '+' });
    }
    s
}

/// Only kings, or kings and a single minor piece: nobody can mate.
fn insufficient(pos: &Position) -> bool {
    let heavy = pos.pieces[PAWN] | pos.pieces[ROOK] | pos.pieces[QUEEN];
    heavy == 0 && (pos.pieces[KNIGHT] | pos.pieces[BISHOP]).count_ones() <= 1
}

fn state_json(pos: &Position, game: &[u64]) -> String {
    let moves = legal(pos);
    let reps = game.iter().filter(|&&h| h == pos.hash).count();
    let status = if moves.is_empty() {
        if pos.in_check() { "checkmate" } else { "stalemate" }
    } else if pos.halfmove >= 100 {
        "fifty"
    } else if reps >= 2 {
        "repetition"
    } else if insufficient(pos) {
        "material"
    } else {
        "ongoing"
    };
    let list: Vec<String> = moves.iter().map(|&m| format!("[\"{}\",\"{}\"]", m.to_uci(), esc(&san(pos, m)))).collect();
    format!(
        "{{\"fen\":\"{}\",\"turn\":\"{}\",\"check\":{},\"status\":\"{}\",\"moves\":[{}]}}",
        esc(&pos.to_fen()),
        if pos.stm == WHITE { "w" } else { "b" },
        pos.in_check(),
        status,
        list.join(",")
    )
}

/// The current state again (FEN, side to move, check, status, legal moves with SAN).
#[unsafe(no_mangle)]
pub extern "C" fn ir_state() -> *const u8 {
    with(|st| {
        let j = state_json(&st.pos, &st.game);
        reply(st, j)
    })
    .unwrap_or(std::ptr::null())
}

/// Searches the current position. Limits of 0 are unset. Returns
/// {"best","san","score","mate","depth","nodes","pv":[[uci,san]...],"lines":[[uci,san,score]...]}.
#[unsafe(no_mangle)]
pub extern "C" fn ir_go(nodes: u32, movetime_ms: u32, depth: u32, multipv: u32) -> *const u8 {
    with(|st| {
        let limits = Limits {
            nodes: (nodes > 0).then_some(nodes as u64),
            movetime: (movetime_ms > 0).then_some(movetime_ms as u64),
            depth: (depth > 0).then_some(depth as i32),
            multipv: multipv.max(1) as usize,
            ..Default::default()
        };
        st.shared.stop.store(false, std::sync::atomic::Ordering::Relaxed);
        let r = go_smp(&mut st.searchers, &st.pos, &st.game, &limits, &st.shared);
        let mut p = st.pos.clone();
        let mut pv = Vec::new();
        for &m in &r.pv {
            if !legal(&p).contains(&m) {
                break;
            }
            pv.push(format!("[\"{}\",\"{}\"]", m.to_uci(), esc(&san(&p, m))));
            p.make(m);
        }
        let lines: Vec<String> = r
            .lines
            .iter()
            .filter(|(_, m)| !m.is_null())
            .map(|&(s, m)| format!("[\"{}\",\"{}\",{}]", m.to_uci(), esc(&san(&st.pos, m)), s))
            .collect();
        let mate = if r.score.abs() >= MATE - 1000 {
            let plies = MATE - r.score.abs();
            let n = (plies + 1) / 2;
            (if r.score > 0 { n } else { -n }).to_string()
        } else {
            "null".to_string()
        };
        let best = if r.best.is_null() { String::new() } else { r.best.to_uci() };
        let best_san = if r.best.is_null() { String::new() } else { san(&st.pos, r.best) };
        let j = format!(
            "{{\"best\":\"{}\",\"san\":\"{}\",\"score\":{},\"mate\":{},\"depth\":{},\"nodes\":{},\"pv\":[{}],\"lines\":[{}]}}",
            best,
            esc(&best_san),
            r.score,
            mate,
            r.depth,
            r.nodes,
            pv.join(","),
            lines.join(",")
        );
        reply(st, j)
    })
    .unwrap_or(std::ptr::null())
}
