//! The engine's other jobs, run as programs on small inputs: self-play
//! games, unpacking them into training records, and opening books.

mod common;

use common::{legal, pos};
use ironrook::{
    book::Book,
    data::{RECORD_SIZE, unpack},
    datagen::GameData,
    position::Position,
};
use std::{path::PathBuf, process::Command};

/// An empty folder of this test's own, removed at the end.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("ironrook-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }

    fn file(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().into()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_ironrook")).args(args).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{args:?}: {}\n{text}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    text
}

fn play_games(out: &str, seed: u32, more: &[&str]) -> Vec<GameData> {
    let (out, seed) = (format!("out={out}"), format!("seed={seed}"));
    let mut args = vec!["datagen", "format=games", "nodes=300", "hard_nodes=3000", "positions=3000", "threads=1", &out, &seed];
    args.extend(more);
    run(&args);
    let bytes = std::fs::read(&out[4..]).unwrap();
    let (games, damaged, used) = GameData::parse_all(&bytes);
    assert_eq!((damaged, used), (0, bytes.len()));
    games
}

#[test]
fn self_play_games_are_legal_and_labelled() {
    let d = Dir::new("games");
    let games = play_games(&d.file("a.games"), 3, &["plausible=50", "unique_starts=1"]);
    assert!(games.len() >= 20, "{} games", games.len());
    assert!(games.iter().map(|g| g.positions()).sum::<usize>() >= 3000);
    let mut results = [0; 3];
    for g in &games {
        let mut p = g.start.clone();
        for (m, _) in &g.moves {
            assert!(legal(&p).contains(m), "{} in {}", m.to_uci(), p.to_fen());
            p.make(*m);
        }
        results[g.result as usize] += 1;
        if legal(&p).is_empty() {
            let want = if !p.in_check() { 1 } else if p.stm == 0 { 0 } else { 2 };
            assert_eq!(g.result, want, "{}", p.to_fen());
        }
    }
    assert!(results.iter().all(|&n| n > 0), "white lost / drew / won {results:?}");
    let mut starts: Vec<String> = games.iter().map(|g| g.start.to_fen()).collect();
    starts.sort_unstable();
    starts.dedup();
    assert_eq!(starts.len(), games.len(), "unique_starts gave one start twice");
}

/// The most moves in a row whose scores call the same side won (1000 or more).
/// A move without a stored score (in check, a capture) ends the row: the game
/// saw its score, which may have been lower.
fn longest_win(g: &GameData) -> usize {
    let (mut run, mut most) = (0i32, 0);
    for &(_, s) in &g.moves {
        run = if s == i16::MIN { 0 } else if s >= 1000 { run.max(0) + 1 } else if s <= -1000 { run.min(0) - 1 } else { 0 };
        most = most.max(run.unsigned_abs());
    }
    most as usize
}

#[test]
fn some_games_play_on_after_they_are_won() {
    let d = Dir::new("playon");
    let stop = ["win_score=1000", "win_plies=6"];
    // Games that surely went on, and the scores of 1000 or more in each won game on average.
    let play = |name: &str, pct: &str| {
        let games = play_games(&d.file(name), 9, &[stop[0], stop[1], pct]);
        let won = games.iter().filter(|g| g.result != 1).count();
        let decided = games.iter().flat_map(|g| &g.moves).filter(|(_, s)| *s != i16::MIN && s.abs() >= 1000).count();
        (games.iter().filter(|g| longest_win(g) >= 6).count(), decided as f64 / won as f64)
    };
    let (none, half, all) = (play("none.games", "play_on=0"), play("half.games", "play_on=50"), play("all.games", "play_on=100"));
    assert_eq!(none.0, 0);
    assert!(0 < half.0 && 0 < all.0, "games that went on: {half:?} of half, {all:?} of all");
    assert!(none.1 * 1.2 < half.1 && half.1 * 1.2 < all.1, "scores of 1000 or more in a won game: {none:?} {half:?} {all:?}");
}

#[test]
fn a_game_can_start_from_the_middle_of_another() {
    let d = Dir::new("branch");
    let games = play_games(&d.file("a.games"), 11, &["branch=100", "unique_starts=1"]);
    let board = |p: &Position| p.to_fen().split(' ').take(4).collect::<Vec<_>>().join(" ");
    // One or two legal moves off the line of `g`.
    let branches = |g: &GameData, start: &str| {
        let mut p = g.start.clone();
        g.moves.iter().any(|(m, _)| {
            let found = legal(&p).iter().any(|a| {
                let mut one = p.clone();
                one.make(*a);
                board(&one) == start || legal(&one).iter().any(|b| {
                    let mut two = one.clone();
                    two.make(*b);
                    board(&two) == start
                })
            });
            p.make(*m);
            found
        })
    };
    let mut from_middle = 0;
    let mut i = 1;
    while i < games.len() {
        if branches(&games[i - 1], &board(&games[i].start)) {
            from_middle += 1;
            i += 1; // the next one is a new opening again
        }
        i += 1;
    }
    // (Branches into decided positions are not played.)
    assert!(from_middle * 4 >= games.len(), "{from_middle} of {} games", games.len());
    let fewer = games.iter().filter(|g| g.start.occ().count_ones() < 20).count();
    assert!(fewer > 0, "no start with fewer than 20 pieces");
    let mut starts: Vec<String> = games.iter().map(|g| g.start.to_fen()).collect();
    starts.sort_unstable();
    starts.dedup();
    assert_eq!(starts.len(), games.len());
}

#[test]
fn a_seed_gives_the_same_games_again() {
    let d = Dir::new("seed");
    let bytes = |g: Vec<GameData>| -> Vec<u8> { g.iter().flat_map(|g| g.compact()).collect() };
    let a = bytes(play_games(&d.file("a.games"), 5, &[]));
    assert_eq!(a, bytes(play_games(&d.file("b.games"), 5, &[])));
    assert_ne!(a, bytes(play_games(&d.file("c.games"), 6, &[])));
}

#[test]
fn unpacked_records_are_the_games_positions() {
    let d = Dir::new("unpack");
    let (games, bin) = (d.file("a.games"), d.file("a.bin"));
    let want: Vec<u8> = play_games(&games, 7, &[]).iter().flat_map(|g| g.records()).collect();
    run(&["unpack", &games, &bin]);
    let got = std::fs::read(&bin).unwrap();
    assert_eq!(got.len() % RECORD_SIZE, 0);
    let sorted = |b: &[u8]| {
        let mut v: Vec<Vec<u8>> = b.chunks(RECORD_SIZE).map(|c| c.to_vec()).collect();
        v.sort_unstable();
        v
    };
    assert!(sorted(&got) == sorted(&want), "{} records unpacked, {} expected", got.len() / RECORD_SIZE, want.len() / RECORD_SIZE);
    // Shuffled into training and validation sets: nothing lost, nothing twice.
    let out = d.file("set");
    run(&["unpackall", &out, "100000", "shuffle=0.01", "seed=1", &games]);
    let mut all = std::fs::read(format!("{out}/train.bin")).unwrap();
    let val = std::fs::read(format!("{out}/val.bin")).unwrap();
    assert!(!val.is_empty() && !all.is_empty());
    all.extend(val);
    assert!(sorted(&all) == sorted(&want), "{} records in both sets, {} expected", all.len() / RECORD_SIZE, want.len() / RECORD_SIZE);
    assert!(all.chunks(RECORD_SIZE).all(|r| unpack(r).result <= 2));
}

#[test]
fn opening_lists_are_playable() {
    let d = Dir::new("genbook");
    let file = d.file("book.epd");
    run(&["genbook", &format!("out={file}"), "count=30", "nodes=2000", "seed=4"]);
    let text = std::fs::read_to_string(&file).unwrap();
    let mut fens: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(fens.len(), 30);
    for f in &fens {
        assert!(!legal(&pos(f)).is_empty(), "{f}");
    }
    fens.sort_unstable();
    fens.dedup();
    assert_eq!(fens.len(), 30, "an opening is there twice");
}

#[test]
fn a_match_on_the_clock_reports_how_it_was_used() {
    let engine = env!("CARGO_BIN_EXE_ironrook");
    let args = [&format!("a={engine}"), &format!("b={engine}"), "name_b=old", "tc=0.5+0.02", "ponder=1", "games=2", "concurrency=1"];
    let out = Command::new(env!("CARGO_BIN_EXE_ironrook-match")).args(args).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let clock: Vec<&str> = text.lines().filter(|l| l.starts_with("clock: ")).collect();
    assert_eq!(clock.len(), 2, "{text}");
    assert!(clock[1].starts_with("clock: old ") && clock.iter().all(|l| l.contains(" of 2 games, lowest ") && l.ends_with("losses on time")), "{text}");
    assert!(text.contains("pondering: "), "{text}");
}

#[test]
fn a_match_split_in_parts_adds_up_to_the_whole() {
    let d = Dir::new("match");
    let (book, engine) = (d.file("book.epd"), env!("CARGO_BIN_EXE_ironrook"));
    run(&["genbook", &format!("out={book}"), "count=12", "nodes=500", "seed=9"]);
    let play = |args: &[&str]| -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_ironrook-match")).args(args).output().unwrap();
        assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    let (a, b, book) = (format!("a={engine}"), format!("b={engine}"), format!("book={book}"));
    // Not the same engine twice: one side sees less, so games are won and lost.
    let part = |first: &str, games: &str| play(&[&a, &b, &book, "nodes=600", "b.LmpBase=0", "seed=5", first, games]);
    let line = |text: &str, key: &str| text.lines().find(|l| l.starts_with(key)).unwrap().to_string();
    std::fs::write(d.file("1.log"), part("first=0", "games=8")).unwrap();
    std::fs::write(d.file("2.log"), part("first=4", "games=16")).unwrap();
    std::fs::write(d.file("broken.log"), "engine start failed").unwrap();
    let (whole, sum) = (part("first=0", "games=24"), play(&[&format!("sum={}", d.file("")), "sprt=0,5"]));
    assert!(sum.starts_with("2 matches"), "{sum}");
    assert_eq!(line(&sum, "final").split("  LLR").next(), Some(&*line(&whole, "final")));
    let endings = |t: &str| {
        let mut v: Vec<String> = line(t, "endings: ")[9..].split(", ").map(String::from).collect();
        v.sort_unstable();
        v
    };
    assert_eq!(endings(&sum), endings(&whole));
    assert!(line(&sum, "SPRT").contains("inconclusive"));
}

#[test]
fn a_move_book_gives_legal_moves_by_weight() {
    let d = Dir::new("makebook");
    let file = d.file("book.txt");
    run(&["makebook", &format!("out={file}"), "plies=2", "nodes=3000", "width=3", "margin=60"]);
    let book = Book::load(&file).unwrap();
    let start = Position::default();
    assert!(!book.is_empty() && book.len() >= 2);
    for r in 0..500 {
        assert!(legal(&start).contains(&book.probe(&start, r).expect("the start position is in the book")));
    }
    assert!(book.probe(&pos("8/8/4k3/8/8/3QK3/8/8 w - - 0 1"), 1).is_none());

    // Weights are shares; illegal moves and other lines are passed over.
    std::fs::write(&file, format!("# a comment\n\n{:016x} e2e4:3 d2d4:1 e2e5:50 junk  # start\n", start.hash)).unwrap();
    let book = Book::load(&file).unwrap();
    let count = |m: &str| (0..400).filter(|&r| book.probe(&start, r).unwrap().to_uci() == m).count();
    assert_eq!((count("e2e4"), count("d2d4")), (300, 100));
    std::fs::write(&file, "not-a-hash e2e4:1\n").unwrap();
    assert!(Book::load(&file).is_err());
    assert!(Book::load("/nonexistent/book.txt").is_err());
}

#[test]
fn a_players_book_has_one_move_for_each_of_our_positions() {
    let d = Dir::new("minebook");
    let file = d.file("book.txt");
    run(&["makebook", &format!("out={file}"), "plies=4", "nodes=2000", "mine=4000", "width=3", "threads=2", "hash=1"]);
    let text = std::fs::read_to_string(&file).unwrap();
    let mut count = [0, 0];
    for l in text.lines() {
        let (moves, fen) = l.split_once("  # ").unwrap();
        assert_eq!(moves.split(' ').count(), 2, "one move: {l}");
        count[pos(fen).stm] += 1;
    }
    // White: the start and up to 3 replies to its move; Black: up to 3 first
    // moves, and up to 3 replies to each answer.
    assert!((2..=4).contains(&count[0]) && (2..=12).contains(&count[1]), "{count:?}");
    let book = Book::load(&file).unwrap();
    let start = Position::default();
    let first = book.probe(&start, 0).expect("the start position is in the book");
    assert!((1..50).all(|r| book.probe(&start, r) == Some(first)));
    // One half, with White's first move given.
    run(&["makebook", &format!("out={file}"), "plies=3", "nodes=2000", "mine=4000", "width=3", "hash=1", "side=white", "first=a2a3"]);
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(text.lines().count() > 1 && text.lines().all(|l| pos(l.split_once("  # ").unwrap().1).stm == 0), "{text}");
    assert_eq!(Book::load(&file).unwrap().probe(&start, 0).unwrap().to_uci(), "a2a3");
}

#[test]
fn bench_counts_the_same_nodes_every_time() {
    let count = || run(&["bench", "7"]).lines().last().unwrap().split(' ').next().unwrap().parse::<u64>().unwrap();
    let n = count();
    assert!(n > 10_000);
    assert_eq!(n, count());
}
