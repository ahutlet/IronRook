//! Net files that are cut, damaged or something else entirely are refused
//! with a message: they never crash the engine or load as a net.

use crate::common::Rng;
use ironrook::nnue::Network;

#[test]
fn junk_is_refused() {
    assert!(Network::from_bytes(&[]).is_err());
    assert!(Network::from_bytes(b"HDXN").is_err());
    assert!(Network::from_bytes(b"not a net at all, just some text that is long enough to hold a header").is_err());
    let mut rng = Rng(51);
    for len in [1, 7, 64, 100, 4096, 100_000] {
        let junk: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        assert!(Network::from_bytes(&junk).is_err());
        // The right first bytes, then junk: sizes and flags out of a dice cup.
        for version in 0..8u32 {
            let mut f = b"HDXN".to_vec();
            f.extend(version.to_le_bytes());
            f.extend(&junk);
            assert!(Network::from_bytes(&f).is_err(), "version {version}, {len} bytes");
        }
    }
    assert!(Network::load("/nonexistent/net.nnue").is_err());
}
