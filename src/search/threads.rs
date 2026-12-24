//! Several threads searching the same position (Lazy SMP).

use super::*;

/// Searches with every searcher: `searchers[0]` is the main thread (it owns
/// the clock and the answer), the rest are Lazy SMP helpers.
pub fn go_smp(searchers: &mut [Box<Searcher>], pos: &Position, game: &[u64], limits: &Limits, shared: &Shared) -> SearchResult {
    shared.nodes.store(0, Relaxed);
    let (main, helpers) = searchers.split_first_mut().expect("at least one searcher");
    main.is_main = true;
    main.has_helpers = !helpers.is_empty();
    if helpers.is_empty() {
        return main.go(pos, game, limits, shared);
    }
    // The same contempt: its draw scores go into the shared table.
    let helper_limits = Limits { infinite: true, contempt: limits.contempt, searchmoves: limits.searchmoves.clone(), ..Default::default() };
    std::thread::scope(|s| {
        for h in helpers.iter_mut() {
            h.is_main = false;
            h.has_helpers = false;
            h.print_info = false;
            let hl = &helper_limits;
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn_scoped(s, move || h.go(pos, game, hl, shared))
                .expect("spawn helper thread");
        }
        let r = main.go(pos, game, limits, shared);
        shared.stop.store(true, Relaxed);
        r
    })
}
