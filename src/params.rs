//! Search parameters that can be changed at run time through UCI
//! (`setoption name <Name> value <v>`), for testing a heuristic on and off
//! with one binary and, later, for tuning. Reads are relaxed atomic loads.

use std::sync::atomic::{AtomicI32, Ordering::Relaxed};

macro_rules! params {
    ($( $id:ident = $name:literal, $default:expr, $min:expr, $max:expr; )*) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[derive(Clone, Copy)]
        #[repr(usize)]
        pub enum P { $( $id, )* }
        pub const ALL: &[(&str, i32, i32, i32)] = &[ $( ($name, $default, $min, $max), )* ];
        static VALUES: [AtomicI32; ALL.len()] = [ $( AtomicI32::new($default), )* ];
    };
}

params! {
    RazorBase = "RazorBase", 400, 0, 100_000;
    RazorMult = "RazorMult", 300, 0, 10_000;
    ProbCut = "ProbCutMargin", 200, 0, 100_000;
    LmrCut = "LmrCutNode", 1, 0, 3;
    LmrTtCapture = "LmrTtCapture", 1, 0, 3;
    IirCut = "IirCutNode", 1, 0, 1;
    AspFailHigh = "AspFailHighReduce", 1, 0, 1;
    CorrNonPawn = "CorrNonPawn", 1, 0, 1;
    FiftyFade = "FiftyFade", 1, 0, 1;
    Threats = "ThreatOrdering", 1, 0, 1;
}

#[inline(always)]
pub fn get(p: P) -> i32 {
    VALUES[p as usize].load(Relaxed)
}

/// Sets a parameter by its UCI name (case-insensitive); false if unknown.
pub fn set(name: &str, value: i32) -> bool {
    match ALL.iter().position(|(n, ..)| n.eq_ignore_ascii_case(name)) {
        Some(i) => {
            let (_, _, lo, hi) = ALL[i];
            VALUES[i].store(value.clamp(lo, hi), Relaxed);
            true
        }
        None => false,
    }
}

/// `option name ...` lines for the UCI handshake.
pub fn uci_options() -> Vec<String> {
    ALL.iter()
        .map(|(n, d, lo, hi)| format!("option name {n} type spin default {d} min {lo} max {hi}"))
        .collect()
}
