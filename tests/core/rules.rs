//! A second set of chess rules, written the slow and plain way (a board of
//! letters, no bitboards), played side by side with the engine's.

use crate::common::{Rng, fens, legal, pos};
use std::collections::BTreeSet;

type Sq = (i32, i32); // file, rank

#[derive(Clone)]
struct Plain {
    b: [[u8; 8]; 8], // [rank][file], FEN letters, b'.' empty
    white: bool,
    castling: String,
    ep: Option<Sq>, // behind any pawn that just moved two squares
    halfmove: u32,
}

const KNIGHT: [Sq; 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
const ROOK: [Sq; 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP: [Sq; 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

fn name((f, r): Sq) -> String {
    format!("{}{}", (b'a' + f as u8) as char, r + 1)
}

impl Plain {
    fn new(fen: &str) -> Plain {
        let f: Vec<&str> = fen.split(' ').collect();
        let mut b = [[b'.'; 8]; 8];
        for (i, row) in f[0].split('/').enumerate() {
            let mut file = 0;
            for c in row.bytes() {
                if c.is_ascii_digit() {
                    file += (c - b'0') as usize;
                } else {
                    b[7 - i][file] = c;
                    file += 1;
                }
            }
        }
        let ep = (f[3] != "-").then(|| ((f[3].as_bytes()[0] - b'a') as i32, (f[3].as_bytes()[1] - b'1') as i32));
        Plain { b, white: f[1] == "w", castling: f[2].into(), ep, halfmove: f[4].parse().unwrap() }
    }

    fn at(&self, (f, r): Sq) -> Option<u8> {
        ((0..8).contains(&f) && (0..8).contains(&r)).then(|| self.b[r as usize][f as usize])
    }

    fn own(&self, c: u8, white: bool) -> bool {
        c != b'.' && c.is_ascii_uppercase() == white
    }

    fn attacked(&self, (f, r): Sq, by_white: bool) -> bool {
        let is = |s: Sq, kinds: &[u8]| self.at(s).is_some_and(|c| self.own(c, by_white) && kinds.contains(&c.to_ascii_lowercase()));
        let back = if by_white { -1 } else { 1 };
        if is((f - 1, r + back), b"p") || is((f + 1, r + back), b"p") || KNIGHT.iter().any(|d| is((f + d.0, r + d.1), b"n")) {
            return true;
        }
        for (dirs, kinds) in [(ROOK, b"rq"), (BISHOP, b"bq")] {
            for d in dirs {
                if is((f + d.0, r + d.1), b"k") {
                    return true;
                }
                let mut s = (f + d.0, r + d.1);
                while let Some(c) = self.at(s) {
                    if c != b'.' {
                        if is(s, kinds) {
                            return true;
                        }
                        break;
                    }
                    s = (s.0 + d.0, s.1 + d.1);
                }
            }
        }
        false
    }

    fn in_check(&self, white: bool) -> bool {
        let k = if white { b'K' } else { b'k' };
        let (r, f) = (0..64).map(|i| (i / 8, i % 8)).find(|&(r, f)| self.b[r][f] == k).unwrap();
        self.attacked((f as i32, r as i32), !white)
    }

    /// Every move that follows the pieces' paths, checks ignored: (from, to, promotion).
    fn paths(&self) -> Vec<(Sq, Sq, Option<u8>)> {
        let (w, mut out) = (self.white, Vec::new());
        for i in 0..64 {
            let s: Sq = (i % 8, i / 8);
            let c = self.at(s).unwrap();
            if !self.own(c, w) {
                continue;
            }
            let free = |t: Sq| self.at(t).is_some_and(|c| !self.own(c, w));
            let mut slide = |dirs: &[Sq]| {
                for d in dirs {
                    let mut t = (s.0 + d.0, s.1 + d.1);
                    while free(t) {
                        out.push((s, t, None));
                        if self.at(t) != Some(b'.') {
                            break;
                        }
                        t = (t.0 + d.0, t.1 + d.1);
                    }
                }
            };
            match c.to_ascii_lowercase() {
                b'r' => slide(&ROOK),
                b'b' => slide(&BISHOP),
                b'q' => {
                    slide(&ROOK);
                    slide(&BISHOP);
                }
                b'n' => out.extend(KNIGHT.iter().map(|d| (s.0 + d.0, s.1 + d.1)).filter(|&t| free(t)).map(|t| (s, t, None))),
                b'k' => {
                    out.extend(ROOK.iter().chain(&BISHOP).map(|d| (s.0 + d.0, s.1 + d.1)).filter(|&t| free(t)).map(|t| (s, t, None)));
                    let empty = |files: &[i32]| files.iter().all(|&f| self.at((f, s.1)) == Some(b'.'));
                    let safe = |files: &[i32]| files.iter().all(|&f| !self.attacked((f, s.1), !w));
                    if self.castling.contains(if w { 'K' } else { 'k' }) && empty(&[5, 6]) && safe(&[4, 5, 6]) {
                        out.push((s, (6, s.1), None));
                    }
                    if self.castling.contains(if w { 'Q' } else { 'q' }) && empty(&[1, 2, 3]) && safe(&[2, 3, 4]) {
                        out.push((s, (2, s.1), None));
                    }
                }
                _ => {
                    let (up, first, last) = if w { (1, 1, 7) } else { (-1, 6, 0) };
                    let mut to = Vec::new();
                    if self.at((s.0, s.1 + up)) == Some(b'.') {
                        to.push((s.0, s.1 + up));
                        if s.1 == first && self.at((s.0, s.1 + 2 * up)) == Some(b'.') {
                            to.push((s.0, s.1 + 2 * up));
                        }
                    }
                    to.extend([(s.0 - 1, s.1 + up), (s.0 + 1, s.1 + up)].into_iter().filter(|&t| self.at(t).is_some_and(|c| self.own(c, !w)) || self.ep == Some(t)));
                    for t in to {
                        if t.1 == last {
                            out.extend(b"nbrq".iter().map(|&p| (s, t, Some(p))));
                        } else {
                            out.push((s, t, None));
                        }
                    }
                }
            }
        }
        out
    }

    fn make(&self, (s, t, promo): (Sq, Sq, Option<u8>)) -> Plain {
        let (mut n, c) = (self.clone(), self.at(s).unwrap());
        let mut put = |(f, r): Sq, c: u8| n.b[r as usize][f as usize] = c;
        let (pawn, king) = (c.eq_ignore_ascii_case(&b'p'), c.eq_ignore_ascii_case(&b'k'));
        put(s, b'.');
        put(t, promo.map_or(c, |p| if self.white { p.to_ascii_uppercase() } else { p }));
        if pawn && Some(t) == self.ep {
            put((t.0, s.1), b'.');
        }
        if king && (t.0 - s.0).abs() == 2 {
            let (from, to) = if t.0 == 6 { (7, 5) } else { (0, 3) };
            put((from, s.1), b'.');
            put((to, s.1), if self.white { b'R' } else { b'r' });
        }
        n.ep = (pawn && (t.1 - s.1).abs() == 2).then_some((s.0, (s.1 + t.1) / 2));
        for (corner, right) in [((7, 0), "K"), ((0, 0), "Q"), ((7, 7), "k"), ((0, 7), "q"), ((4, 0), "KQ"), ((4, 7), "kq")] {
            if s == corner || t == corner {
                n.castling.retain(|c| !right.contains(c));
            }
        }
        n.halfmove = if pawn || self.at(t) != Some(b'.') { 0 } else { self.halfmove + 1 };
        n.white = !self.white;
        n
    }

    fn legal(&self) -> Vec<(String, Plain)> {
        self.paths()
            .into_iter()
            .map(|m| (format!("{}{}{}", name(m.0), name(m.1), m.2.map_or(String::new(), |p| (p as char).to_string())), self.make(m)))
            .filter(|(_, n)| !n.in_check(self.white))
            .collect()
    }

    fn rows(&self) -> String {
        self.b.iter().rev().map(|r| std::str::from_utf8(r).unwrap()).collect::<Vec<_>>().join("/")
    }
}

/// FEN rows with every empty square written out.
fn rows(fen: &str) -> String {
    fen.split(' ').next().unwrap().chars().map(|c| c.to_digit(10).map_or(c.to_string(), |n| ".".repeat(n as usize))).collect()
}

/// Two independent sets of rules must allow the same moves and reach the same
/// boards, through whole random games from every test position.
#[test]
fn a_second_set_of_rules_agrees() {
    let (mut rng, mut compared) = (Rng(11), 0);
    for fen in fens() {
        for _ in 0..12 {
            let (mut p, mut q) = (pos(fen), Plain::new(fen));
            for ply in 0..150 {
                let ours: BTreeSet<String> = legal(&p).iter().map(|m| m.to_uci()).collect();
                let theirs = q.legal();
                let names: BTreeSet<String> = theirs.iter().map(|(n, _)| n.clone()).collect();
                assert_eq!(ours, names, "{} ({ply} plies from {fen})", p.to_fen());
                assert_eq!(p.in_check(), q.in_check(q.white));
                compared += 1;
                if theirs.is_empty() {
                    break;
                }
                let (n, next) = &theirs[rng.below(theirs.len())];
                p.make(p.parse_uci_move(n).unwrap());
                q = next.clone();
                let now = p.to_fen();
                assert_eq!(rows(&now), q.rows(), "after {n}");
                assert_eq!(now.split(' ').nth(2).unwrap().trim_matches('-'), q.castling.trim_matches('-'), "{now} after {n}");
                assert_eq!(p.halfmove as u32, q.halfmove, "{now} after {n}");
            }
        }
    }
    assert!(compared > 20_000, "only {compared} positions compared");
}
