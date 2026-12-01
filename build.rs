//! Embeds a network when IRONROOK_NET points at one:
//!     IRONROOK_NET=nets/net.nnue cargo build --release
//! Without it the binary carries no network (hand-written eval unless
//! `setoption name EvalFile` loads one).

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=IRONROOK_NET");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("embedded.nnue");
    match std::env::var("IRONROOK_NET") {
        Ok(path) if !path.is_empty() => {
            println!("cargo:rerun-if-changed={path}");
            std::fs::copy(&path, &out).unwrap_or_else(|e| panic!("IRONROOK_NET={path}: {e}"));
        }
        _ => std::fs::write(&out, []).unwrap(),
    }
}
