fn main() {
    ironrook::attacks::init();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("bench") => {
            // bench [depth] [EvalFile=<net>] [Name=value ...]: a net from a file
            // instead of the built-in one, and search parameters for A/B timing.
            let depth = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(ironrook::bench::DEPTH);
            for a in args.iter().skip(2).filter(|a| a.contains('=')) {
                let (k, v) = a.split_once('=').unwrap();
                if k.eq_ignore_ascii_case("EvalFile") {
                    ironrook::nnue::load_current(v).unwrap_or_else(|e| panic!("EvalFile={v}: {e}"));
                } else {
                    assert!(ironrook::params::set(k, v.parse().expect("integer value")), "unknown parameter {k}");
                }
            }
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
        Some("calibrate") => {
            let a = |i: usize| args.get(i).expect("calibrate <checkpoint dir> <net> <records> <out net> [n]").as_str();
            let n = args.get(6).map_or(40_000, |v| v.parse().expect("number of positions"));
            if let Err(e) = ironrook::netcheck::calibrate(a(2), a(3), a(4), a(5), n) {
                println!("calibrate: {e}");
                std::process::exit(1);
            }
        }
        Some("xcheck") => {
            let a = |i: usize| args.get(i).expect("xcheck <checkpoint dir> <net> <val records> [n]").as_str();
            let n = args.get(5).map_or(2000, |v| v.parse().expect("n"));
            std::process::exit(if ironrook::netcheck::xcheck(a(2), a(3), a(4), n) { 0 } else { 1 });
        }
        Some("unpack") => ironrook::datagen::unpack_file(
            args.get(2).expect("unpack <games file> <records file>"),
            args.get(3).expect("unpack <games file> <records file>"),
        ),
        Some("unpackall") => {
            let usage = "unpackall <out dir> <validation games per million> [tb=<syzygy dirs>] [shuffle=<memory GB>] [seed=<n>] [threads=<n>] [scale=<gen>:<factor>,...] <games files...>";
            let (mut tb, mut shuffle, mut seed, mut i) = (None, None, 1u64, 4);
            let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            let mut scale = Vec::new();
            while let Some((k, v)) = args.get(i).and_then(|a| a.split_once('=')) {
                match k {
                    "tb" => tb = Some(v),
                    "shuffle" => shuffle = Some(v.parse::<f64>().expect(usage)),
                    "seed" => seed = v.parse().expect(usage),
                    "threads" => threads = v.parse().expect(usage),
                    "scale" => {
                        let one = |s: &str| s.split_once(':').and_then(|(g, f)| Some((g.to_string(), f.parse::<f64>().ok().filter(|f| *f > 0.0)?)));
                        scale = v.split(',').map(one).collect::<Option<Vec<_>>>().expect(usage);
                    }
                    _ => break,
                }
                i += 1;
            }
            ironrook::datagen::unpack_all(
                args.get(2).expect(usage),
                args.get(3).and_then(|v| v.parse().ok()).expect(usage),
                tb,
                shuffle.map(|m| (m, seed)),
                &scale,
                threads,
                &args[i..],
            )
        }
        Some("tbprobe") => ironrook::tb::tbprobe_cmd(
            args.get(2).expect("tbprobe <tablebase dirs> [FEN file]"),
            args.get(3).map(String::as_str),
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
