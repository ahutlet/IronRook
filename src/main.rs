fn main() {
    ironrook::attacks::init();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("bench") => {
            let depth = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(ironrook::bench::DEPTH);
            ironrook::bench::run(depth);
        }
        Some("datagen") => match ironrook::datagen::Config::from_args(&args[2..]) {
            Ok(cfg) => ironrook::datagen::run(cfg),
            Err(e) => {
                eprintln!("datagen: {e}");
                std::process::exit(2);
            }
        },
        Some("checknet") => {
            let ok = ironrook::datagen::checknet(
                args.get(2).expect("checknet <net> <check file>"),
                args.get(3).expect("checknet <net> <check file>"),
            );
            std::process::exit(if ok { 0 } else { 1 });
        }
        Some("unpack") => ironrook::datagen::unpack_file(
            args.get(2).expect("unpack <games file> <records file>"),
            args.get(3).expect("unpack <games file> <records file>"),
        ),
        Some("genbook") => ironrook::datagen::genbook(&args[2..]),
        Some("makebook") => ironrook::book::make_book(&args[2..]),
        Some("evalbench") => ironrook::nnue::evalbench(
            args.get(2).expect("evalbench <net> <check file>"),
            args.get(3).expect("evalbench <net> <check file>"),
        ),
        Some("datastats") => ironrook::datagen::stats(args.get(2).expect("datastats <file>")),
        _ => ironrook::uci::run(),
    }
}
