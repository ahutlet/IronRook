fn main() {
    ironrook::attacks::init();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("bench") => {
            let depth = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(ironrook::bench::DEPTH);
            ironrook::bench::run(depth);
        }
        _ => ironrook::uci::run(),
    }
}
