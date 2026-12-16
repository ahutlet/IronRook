// CPU checks of the GPU chess core against the Rust engine's numbers.
//   g++ -O2 -std=c++17 -o test test.cpp && ./test perft
#include "../core/net_host.h"
#include "../core/datagen.h"
#include <memory>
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

// ---- network ----
static HostNet NET;
static u64 rng_state = 1;
static u64 rnd() {
    rng_state += 0x9E3779B97F4A7C15ull;
    u64 z = rng_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static int eval_full(const Position &p) {
    static i16 acc[2][NN_H];
    static u16 rows[512];
    NetW W = host_weights(NET);
    for (int persp = 0; persp < 2; persp++) acc_refresh(T, NET.c, W, p, persp, acc[persp], rows, 0, 1);
    i32 z[NN_L1];
    l1_partial(W, acc[p.stm], acc[p.stm ^ 1], out_bucket(occ_of(p)), z, 0, 1);
    return nn_tail(NET.c, out_bucket(occ_of(p)), z);
}

// Random positions from random playouts (what the Rust engine is asked to score too).
static int gen_fens(int n, u64 seed) {
    rng_state = seed;
    Position start;
    from_fen(T, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", start);
    int made = 0;
    while (made < n) {
        Position p = start;
        int plies = 4 + (int)(rnd() % 120);
        bool ok = true;
        for (int i = 0; i < plies; i++) {
            Move l[MAX_MOVES];
            int k = generate(T, p, l, false);
            if (!k) { ok = false; break; }
            // Mostly captures when there are any: reaches varied material counts.
            Move c[MAX_MOVES];
            int nc = 0;
            for (int j = 0; j < k; j++) if (m_capture(l[j])) c[nc++] = l[j];
            Move m = (nc && rnd() % 3 == 0) ? c[rnd() % nc] : l[rnd() % k];
            make_move(T, p, m);
        }
        if (!ok) continue;
        Move l[MAX_MOVES];
        if (!generate(T, p, l, false)) continue;
        printf("%s\n", to_fen(p).c_str());
        made++;
    }
    return 0;
}

static int eval_fens(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return printf("cannot open %s\n", path), 1;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        std::string fen(line);
        while (!fen.empty() && (fen.back() == '\n' || fen.back() == '\r')) fen.pop_back();
        if (fen.empty()) continue;
        Position p;
        if (!from_fen(T, fen, p)) return printf("bad fen %s\n", fen.c_str()), 1;
        printf("%d\n", eval_full(p));
    }
    fclose(f);
    return 0;
}

// Accumulators brought forward move by move must equal full rebuilds.
static int test_incremental(int games, u64 seed) {
    rng_state = seed;
    NetW W = host_weights(NET);
    static i16 acc[2][2][NN_H];  // [ply parity][persp]
    static i16 full[NN_H];
    static u16 rows[512];
    u32 recs[MAX_RECORDS];
    u32 pa[4], ps[4];
    u16 xa[MAX_RECORDS + 2], xs[MAX_RECORDS + 2];
    long checked = 0, refreshes = 0;
    int bad = 0, max_recs = 0;
    for (int g = 0; g < games && !bad; g++) {
        Position p;
        from_fen(T, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", p);
        int cur = 0;
        for (int persp = 0; persp < 2; persp++) acc_refresh(T, NET.c, W, p, persp, acc[cur][persp], rows, 0, 1);
        for (int ply = 0; ply < 300; ply++) {
            Move l[MAX_MOVES];
            int k = generate(T, p, l, false);
            if (!k || p.halfmove >= 100) break;
            Move m = l[rnd() % k];
            int nrec = x_move_records(T, NET.c, p, m, recs);
            if (nrec > max_recs) max_recs = nrec;
            Position c = p;
            make_move(T, c, m);
            int nxt = cur ^ 1;
            for (int persp = 0; persp < 2; persp++) {
                if (persp == p.stm && needs_refresh(NET.c, p, m)) {
                    acc_refresh(T, NET.c, W, c, persp, acc[nxt][persp], rows, 0, 1);
                    refreshes++;
                    continue;
                }
                Orient o = orient_of(NET.c, king_sq(c, persp), persp);
                int na, ns, nxa, nxs;
                move_psq_rows(o, persp, p, m, pa, na, ps, ns);
                move_x_rows(T, NET.c, recs, nrec, persp, o.flip, p.halfmove, c.halfmove, xa, nxa, xs, nxs);
                acc_update(W, acc[cur][persp], acc[nxt][persp], pa, na, ps, ns, xa, nxa, xs, nxs, 0, 1);
            }
            for (int persp = 0; persp < 2 && !bad; persp++) {
                acc_refresh(T, NET.c, W, c, persp, full, rows, 0, 1);
                if (memcmp(full, acc[nxt][persp], sizeof full)) {
                    printf("MISMATCH after %s in %s (persp %d)\n", move_uci(m).c_str(), to_fen(p).c_str(), persp);
                    bad++;
                }
                checked++;
            }
            p = c;
            cur = nxt;
        }
    }
    printf("incremental: %s, %ld accumulators checked (%ld king refreshes), most records for one move %d\n",
           bad ? "FAILED" : "all equal full rebuilds", checked, refreshes, max_recs);
    return bad;
}

// Self-play games on the CPU with the portable datagen loop (one game at a time).
static int gen_games(const char *out_path, int games, u32 nodes, u64 seed) {
    NetW W = host_weights(NET);
    std::unique_ptr<Game> g(new Game());
    std::unique_ptr<DataGame> d(new DataGame());
    std::unique_ptr<SharedHist> sh(new SharedHist());
    DgConfig cfg = gen17_config(nodes);
    d->rng = seed;
    d->state = DG_NEW;
    std::vector<u8> out;
    long positions = 0, plies = 0;
    u64 nodes_total = 0;
    int res[3] = {0, 0, 0};
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < games; k++) {
        while (d->state != DG_OVER) {
            nn_exec(NET.c, W, *g, 0, 1);
            u32 st = d->state;
            nodes_total += dg_step(T, NET.c, *g, *sh, *d, cfg, 1u << 30);
            if ((st == DG_SEARCH || st == DG_FIRST) && g->s.done && getenv("GEN_TRACE"))
                fprintf(stderr, "search: %u nodes (soft %u), depth %d, score %d\n", g->s.nodes, g->s.soft, g->s.depth, g->s.best_score);
        }
        append_compact(*d, out);
        res[d->result]++;
        plies += d->n;
        for (u32 i = 0; i < d->n; i++) positions += d->scores[i] != SKIP_SCORE;
        d->state = DG_NEW;
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    FILE *f = fopen(out_path, "wb");
    fwrite(out.data(), 1, out.size(), f);
    fclose(f);
    printf("searches: %u, %.0f nodes each on average\n", d->searches, (double)d->search_nodes / (d->searches ? d->searches : 1));
    printf("%d games (white %d, draws %d, black %d, %u rejected openings): %ld plies, %ld training positions, %zu bytes; %.1f s, %.0f positions/s, ~%.0fk nodes/s\n",
           games, res[2], res[1], res[0], d->rejected, plies, positions, out.size(), s, positions / s, nodes_total / s / 1000);
    return 0;
}

int main(int argc, char **argv) {
    build_tables(T);
    const char *what = argc > 1 ? argv[1] : "perft";
    if (!strcmp(what, "perft")) return test_perft(argc > 2 ? strtoull(argv[2], 0, 10) : 20000000ull);
    if (!strcmp(what, "fens")) return gen_fens(argc > 2 ? atoi(argv[2]) : 1000, argc > 3 ? strtoull(argv[3], 0, 10) : 1);
    if (argc < 3) return printf("usage: test eval|incr <net> ...\n"), 1;
    std::string err;
    if (!load_net(argv[2], NET, err)) return printf("%s\n", err.c_str()), 1;
    if (!strcmp(what, "eval")) return eval_fens(argv[3]);
    if (!strcmp(what, "gen")) return gen_games(argv[3], argc > 4 ? atoi(argv[4]) : 10, argc > 5 ? (u32)atoi(argv[5]) : 5000, 12345);
    if (!strcmp(what, "incr")) return test_incremental(argc > 3 ? atoi(argv[3]) : 200, 7);
    printf("unknown test %s\n", what);
    return 1;
}
