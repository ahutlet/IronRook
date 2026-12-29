//! The engine's settings (src/params.rs): sane defaults, all of them used,
//! all of them documented.

use ironrook::params::{ALL, P, get, set, uci_options};
use std::{
    collections::HashSet,
    io::Write,
    process::{Command, Stdio},
};

#[test]
fn defaults_lie_in_their_ranges_and_names_are_unique() {
    let mut names = HashSet::new();
    for &(name, default, lo, hi) in ALL {
        assert!(lo < hi && (lo..=hi).contains(&default), "{name}: {default} is not in {lo}..={hi}");
        assert!(names.insert(name.to_lowercase()), "{name} is there twice");
        assert!(name.chars().all(|c| c.is_ascii_alphanumeric()), "{name}: not one plain word");
    }
}

#[test]
fn values_are_kept_inside_their_range() {
    let &(name, default, lo, hi) = ALL.iter().find(|p| p.0 == "TmShareMax").unwrap();
    assert!(set(&name.to_uppercase(), hi + 1000), "names are read in any case");
    assert_eq!(get(P::TmShareMax), hi);
    assert!(set(name, i32::MIN));
    assert_eq!(get(P::TmShareMax), lo);
    assert!(set(name, default));
    assert_eq!(get(P::TmShareMax), default);
    assert!(!set("NoSuchSetting", 1));
    assert!(!set("", 1));
}

#[test]
fn the_handshake_lists_only_what_a_user_may_want() {
    assert!(uci_options().is_empty());
    let options = |all: &str| {
        let mut p = Command::new(env!("CARGO_BIN_EXE_ironrook")).env("IRONROOK_ALL_OPTIONS", all).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        p.stdin.take().unwrap().write_all(b"uci\nquit\n").unwrap();
        let out = String::from_utf8(p.wait_with_output().unwrap().stdout).unwrap();
        out.lines().filter_map(|l| l.strip_prefix("option name ")).map(|l| l.split(" type ").next().unwrap().to_string()).collect::<Vec<_>>()
    };
    let shown = options("0");
    assert_eq!(shown.len(), 14, "{shown:?}");
    // The internal ones are there when asked for.
    let all = options("1");
    assert_eq!(all.len(), 14 + 2 + ALL.len());
    for name in ["ContemptScale", "TimeLagPerMove", "TmPonderPct"] {
        assert!(!shown.contains(&name.to_string()) && all.contains(&name.to_string()), "{name}");
    }
}

/// The source of every module but params.rs itself.
fn source() -> String {
    fn add(dir: &std::path::Path, out: &mut String) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                add(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("params.rs") {
                out.push_str(&std::fs::read_to_string(&p).unwrap());
            }
        }
    }
    let mut s = String::new();
    add(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut s);
    s
}

/// A setting nothing reads does nothing: it belongs out.
#[test]
fn every_setting_is_used() {
    let params = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/params.rs")).unwrap();
    let src = source();
    let used: HashSet<&str> = src.split("P::").skip(1).map(|s| s.split(|c: char| !c.is_alphanumeric()).next().unwrap()).collect();
    let mut seen = 0;
    for line in params.lines() {
        // `    Name = "UciName", default, min, max;`
        let Some((id, rest)) = line.trim().split_once(" = \"") else { continue };
        if rest.ends_with(';') && rest.matches(',').count() == 3 {
            assert!(used.contains(id), "nothing reads {id}");
            seen += 1;
        }
    }
    assert_eq!(seen, ALL.len(), "this test misread params.rs");
}

/// The option reference in the book says what the engine does
/// (tools/book_options.py writes it).
#[test]
fn the_book_has_every_default() {
    let page = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/book/src/reference/all-options.md")).unwrap();
    for &(name, default, lo, hi) in ALL {
        let row = page.lines().find(|l| l.starts_with('|') && l.contains(&format!("`{name}`"))).unwrap_or_else(|| panic!("{name} is not in the book: run tools/book_options.py"));
        let want: Vec<String> = if row.contains("| switch |") {
            assert_eq!((lo, hi), (0, 1), "{name}");
            vec![if default == 1 { "on" } else { "off" }.into()]
        } else {
            [default, lo, hi].iter().map(|n| n.to_string()).collect()
        };
        let words: Vec<&str> = row.split(|c: char| !(c.is_alphanumeric() || c == '-')).collect();
        assert!(want.iter().all(|w| words.contains(&w.as_str())), "{name} is {want:?}, the book says {row}: run tools/book_options.py");
    }
}
