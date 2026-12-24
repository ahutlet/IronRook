//! The search (tests/common/search.rs has the tests), and its node-count
//! signature without a net.

mod common;

macro_rules! search_tests {
    ($($name:ident)*) => { $(
        #[test]
        fn $name() {
            common::search::$name();
        }
    )* };
}

search_tests!(finds_the_shortest_mate mate_scores_are_true no_legal_move_scores dead_draws_score_zero
    a_lost_side_takes_the_repetition same_search_twice_is_the_same a_new_game_forgets_the_last
    lines_are_legal_and_scores_in_range limits_are_kept several_lines_are_distinct_and_in_order plays_whole_games
    wins_basic_endings stops_when_told threads_share_the_work a_queen_up_is_winning);

/// The search's behaviour signature at a small depth (bench.txt has the full
/// ones): a change in how it searches changes this number, on purpose, in the
/// same commit; a change meant only for speed or clarity must not.
#[test]
fn signature() {
    ironrook::attacks::init();
    assert_eq!(ironrook::bench::run(10).0, 146_182, "the search plays differently (depth 10, no net)");
}
