//! IronRook: bitboard move generation, alpha-beta search and NNUE evaluation
//! (see AGENTS.md for how the parts fit together).

pub mod attacks;
pub mod bench;
#[cfg(feature = "cutstats")]
pub mod cutstats;
pub mod book;
pub mod data;
pub mod datagen;
pub mod eval;
pub mod movegen;
pub mod nnue;
pub mod params;
pub mod position;
pub mod san;
pub mod search;
pub mod tb;
pub mod mem;
pub mod netcheck;
pub mod threats;
pub mod tt;
pub mod types;
pub mod uci;
