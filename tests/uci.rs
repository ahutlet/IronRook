//! The engine and the match runner as programs: what they answer to odd or
//! wrong input, and that a failure is never silent.

use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc,
    time::{Duration, Instant},
};

const ENGINE: &str = env!("CARGO_BIN_EXE_ironrook");
const MATCH: &str = env!("CARGO_BIN_EXE_ironrook-match");

struct Uci { child: Child, stdin: ChildStdin, rx: mpsc::Receiver<String> }

impl Uci {
    fn new() -> Uci {
        let mut child = Command::new(ENGINE).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let (stdin, stdout) = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || BufReader::new(stdout).lines().map_while(Result::ok).for_each(|l| { let _ = tx.send(l); }));
        Uci { child, stdin, rx }
    }

    fn send(&mut self, s: &str) { writeln!(self.stdin, "{s}").unwrap(); }

    /// The lines up to the one that starts with `prefix`.
    fn until(&mut self, prefix: &str) -> Vec<String> {
        let (end, mut lines) = (Instant::now() + Duration::from_secs(60), Vec::new());
        loop {
            let l = self.rx.recv_timeout(end.saturating_duration_since(Instant::now())).unwrap_or_else(|_| panic!("no '{prefix}' after {lines:?}"));
            lines.push(l);
            if lines.last().unwrap().starts_with(prefix) {
                return lines;
            }
        }
    }

    /// The last `score cp` of a search.
    fn cp(&mut self) -> f64 {
        let lines = self.until("bestmove");
        let l = lines.iter().rfind(|l| l.contains(" score cp ")).unwrap_or_else(|| panic!("no score in {lines:?}"));
        l.split(" score cp ").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap()
    }

    fn best(&mut self) -> String { self.until("bestmove").pop().unwrap().split(' ').nth(1).unwrap().into() }

    fn ready(&mut self) -> Vec<String> {
        self.send("isready");
        self.until("readyok")
    }
}

impl Drop for Uci {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn incomplete_commands_do_no_harm() {
    let mut e = Uci::new();
    for c in ["setoption", "setoption value 3", "setoption name", "setoption name value 3", "setoption name Hash", "position", "position fen", "go depth"] {
        e.send(c);
        e.send("stop");
    }
    e.ready();
    e.send("position startpos");
    e.send("go depth 3");
    assert_ne!(e.best(), "0000");
}

#[test]
fn a_bad_position_is_not_searched() {
    let mut e = Uci::new();
    e.send("position fen knQQQQQQ/ppQ4Q/QQ5Q/Q6Q/Q6Q/Q6Q/Q6Q/QQQQQQQK w - - 0 1");
    e.send("go depth 3");
    assert_eq!(e.best(), "0000");
    e.send("position fen 4k3/8/8/4P3/8/8/8/4K3 w - d6 0 1");
    e.send("go depth 6");
    assert_ne!(e.best(), "0000");
}

#[test]
fn go_infinite_waits_for_stop() {
    let mut e = Uci::new();
    // Nothing left to search: checkmated, and a forced mate that is found at once.
    for (fen, best) in [("7k/5KQ1/8/8/8/8/8/8 b - - 0 1", Some("0000")), ("7k/5K2/8/6Q1/8/8/8/8 w - - 0 1", None)] {
        e.send(&format!("position fen {fen}"));
        e.send("go infinite");
        std::thread::sleep(Duration::from_millis(1500));
        assert!(e.ready().iter().all(|l| !l.starts_with("bestmove")), "{fen}: answered before stop");
        e.send("stop");
        let b = e.best();
        assert!(best.is_none_or(|x| x == b), "{fen}: {b}");
    }
}

#[test]
fn go_limits() {
    let mut e = Uci::new();
    e.send("position startpos");
    e.send("go depth 6 searchmoves a2a3 h2h4");
    assert!(["a2a3", "h2h4"].contains(&e.best().as_str()));
    e.send("setoption name MultiPV value 4");
    e.send("go searchmoves a2a3 h2h4 depth 5");
    let lines = e.until("bestmove");
    assert!(lines.iter().filter(|l| l.contains(" pv ")).all(|l| l.contains(" pv a2a3") || l.contains(" pv h2h4")), "{lines:?}");
    e.send("setoption name MultiPV value 1");
    // Mate in two.
    e.send("position fen 7k/8/5K2/6Q1/8/8/8/8 w - - 0 1");
    e.send("go mate 2");
    let lines = e.until("bestmove");
    assert!(lines[lines.len() - 2].contains("score mate"), "{lines:?}");
    // A node limit counts every thread.
    e.send("setoption name Threads value 4");
    e.send("position startpos");
    e.send("go nodes 400000");
    let lines = e.until("bestmove");
    let nodes: u64 = lines.iter().rev().find_map(|l| l.split(" nodes ").nth(1)).unwrap().split(' ').next().unwrap().parse().unwrap();
    assert!(nodes < 440_000, "{nodes}");
    // The threads vote, and the unfinished depth counts.
    e.send("setoption name SmpVote value 1");
    e.send("setoption name UseUnfinished value 1");
    e.send("position fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1");
    e.send("go movetime 200");
    assert_eq!(e.best(), "d1d8");
}

#[cfg(unix)]
fn script(name: &str, text: &str) -> String {
    use std::os::unix::fs::PermissionsExt;
    let p = std::env::temp_dir().join(format!("ironrook-test-{}-{name}", std::process::id()));
    std::fs::write(&p, text).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p.to_str().unwrap().into()
}

fn play(args: &[&str]) -> (bool, String) {
    let o = Command::new(MATCH).args(args).output().unwrap();
    (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr))
}

#[test]
fn a_match_that_cannot_start_fails() {
    let (ok, text) = play(&["a=/no/such/engine", &format!("b={ENGINE}"), "games=2", "nodes=100"]);
    assert!(!ok && text.contains("engine start failed"), "{text}");
}

/// An engine that hangs, and one that dies, lose one game each time, no more.
#[test]
#[cfg(unix)]
fn a_failing_engine_loses_only_its_own_games() {
    let body = "#!/bin/sh\nn=0\nwhile read -r c rest; do case $c in\nuci) echo uciok;;\nisready) echo readyok;;\nquit) exit;;\ngo) FAIL;;\nesac; done\n";
    let hang = script("hang", &body.replace("FAIL", "sleep 2.6; echo bestmove e2e4"));
    let die = script("die", &body.replace("FAIL", "exit"));
    for bad in [&hang, &die] {
        let (ok, text) = play(&[&format!("a={bad}"), &format!("b={ENGINE}"), "games=4", "concurrency=2", "tc=0.3+0.01"]);
        assert!(ok && text.contains("final: games 4  W 0 D 0 L 4") && text.contains("pairs [2, 0, 0, 0, 0]"), "{text}");
        assert!(text.contains("no move (timeout or crash) 4") && !text.contains("illegal"), "{text}");
        let _ = std::fs::remove_file(bad);
    }
}

#[test]
fn games_are_written_as_pgn() {
    let pgn = std::env::temp_dir().join(format!("ironrook-test-{}.pgn", std::process::id()));
    let (ok, text) = play(&[&format!("a={ENGINE}"), &format!("b={ENGINE}"), "games=2", "nodes=300", &format!("pgn={}", pgn.display())]);
    assert!(ok, "{text}");
    let games = std::fs::read_to_string(&pgn).unwrap();
    let _ = std::fs::remove_file(&pgn);
    assert_eq!(games.matches("[Result ").count(), 2);
    assert!(games.contains("\n1. ") && games.contains(" 2. ") && games.lines().all(|l| l.len() <= 80 || l.starts_with('[')), "{games}");
}

/// Scores are shown normalised (+1.00 = a 50% chance to win) unless asked for
/// raw; the search is the same.
#[test]
fn scores_are_normalised_by_default() {
    let fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNB1K2R w KQkq - 0 1"; // White has no queen
    let (mut shown, mut e) = (Vec::new(), Uci::new());
    for set in ["isready", "setoption name NormalizeScore value false"] {
        e.send(set);
        e.send("ucinewgame");
        e.send(&format!("position fen {fen}"));
        e.send("go nodes 20000");
        shown.push(e.cp());
    }
    let (a, _) = ironrook::search::wdl_params(31);
    assert!(shown[1] < -300.0 && (shown[0] - shown[1] * 100.0 / a).abs() <= 0.5, "{shown:?}");
}
