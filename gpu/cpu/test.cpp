// CPU checks of the GPU chess core against the Rust engine's numbers.
//   g++ -O2 -std=c++17 -o test test.cpp && ./test perft
#include "../core/board.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

static Tables T;

// tests/perft.rs: the standard perft positions and counts.
struct Case {
    const char *fen;
    std::vector<u64> counts;
};
static const std::vector<Case> CASES = {
    {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", {20, 400, 8902, 197281, 4865609, 119060324}},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", {48, 2039, 97862, 4085603, 193690690}},
    {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", {14, 191, 2812, 43238, 674624, 11030083}},
    {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", {6, 264, 9467, 422333, 15833292}},
    {"r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", {6, 264, 9467, 422333, 15833292}},
    {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", {44, 1486, 62379, 2103487, 89941194}},
    {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", {46, 2079, 89890, 3894594, 164075551}},
};

static int test_perft(u64 max_nodes) {
    int bad = 0;
    u64 total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const Case &c : CASES) {
        Position p;
        if (!from_fen(T, c.fen, p)) {
            printf("bad fen %s\n", c.fen);
            return 1;
        }
        for (size_t d = 0; d < c.counts.size(); d++) {
            if (c.counts[d] > max_nodes) break;
            u64 n = perft(T, p, (int)d + 1);
            total += n;
            if (n != c.counts[d]) {
                printf("MISMATCH %s depth %zu: %llu, want %llu\n", c.fen, d + 1, (unsigned long long)n,
                       (unsigned long long)c.counts[d]);
                bad++;
            }
        }
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("perft: %s, %llu nodes in %.2f s (%.1f M/s)\n", bad ? "FAILED" : "all counts match", (unsigned long long)total, s,
           total / s / 1e6);
    return bad;
}

int main(int argc, char **argv) {
    build_tables(T);
    const char *what = argc > 1 ? argv[1] : "perft";
    if (!strcmp(what, "perft")) return test_perft(argc > 2 ? strtoull(argv[2], 0, 10) : 20000000ull);
    printf("unknown test %s\n", what);
    return 1;
}
