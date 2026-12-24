//! SearchV2 (src/search/v2.rs): everything the default search must do, and
//! its own node-count signature.

mod common;

search_tests!(true);

/// SearchV2's behaviour signature, as bench.txt is the default search's: a
/// change in how it searches changes this number, on purpose, in the same
/// commit; a change meant only for speed or clarity must not.
#[test]
fn signature() {
    common::search::use_search(true);
    ironrook::attacks::init();
    assert_eq!(ironrook::bench::run(10).0, 146_182, "SearchV2 searches differently (depth 10, no net)");
}
