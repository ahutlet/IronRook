// Metal host for the GPU chess core (Apple GPUs).
//
//   clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation \
//       -o gpudg gpu/metal/host.mm
//   ./gpudg perft            # gate 1: perft on the GPU, against tests/perft.rs
//
// The kernels are gpu/core's headers plus gpu/metal/kernels.metal, joined and
// compiled at run time, with fast math off (the network's float layers must
// round exactly as the Rust engine's do).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../core/net_host.h"
#include "../core/datagen.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static Tables T;

static std::string read_file(const std::string &path) {
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "cannot read %s\n", path.c_str());
        exit(1);
    }
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

// The core headers in dependency order, without their #pragma/#include lines.
static std::string kernel_source(const std::string &dir) {
    std::string out;
    out += "#pragma METAL fp contract(off)\n";
    for (const char *h : {"core/defs.h", "core/tables.h", "core/board.h", "core/nnue.h", "core/search.h", "core/datagen.h"}) {
        std::istringstream in(read_file(dir + "/" + h));
        std::string line;
        while (std::getline(in, line)) {
            if (line.rfind("#pragma once", 0) == 0 || line.rfind("#include \"", 0) == 0) continue;
            out += line + "\n";
        }
    }
    return out + read_file(dir + "/metal/kernels.metal");
}

struct Gpu {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLBuffer> tables;

    explicit Gpu(const std::string &dir) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "no Metal device\n");
            exit(1);
        }
        queue = [dev newCommandQueue];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;
        opt.languageVersion = MTLLanguageVersion3_0;
        // Profiling switches: GPUDG_DEFINES="NAME=1 OTHER=1" become preprocessor macros.
        if (const char *defs = getenv("GPUDG_DEFINES")) {
            NSMutableDictionary *m = [NSMutableDictionary dictionary];
            std::istringstream in(defs);
            std::string kv;
            while (in >> kv) {
                size_t eq = kv.find('=');
                m[[NSString stringWithUTF8String:kv.substr(0, eq).c_str()]] = @(atoi(eq == std::string::npos ? "1" : kv.substr(eq + 1).c_str()));
            }
            opt.preprocessorMacros = m;
        }
        NSError *err = nil;
        std::string src = kernel_source(dir);
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opt error:&err];
        if (!lib) {
            fprintf(stderr, "Metal compile failed:\n%s\n", err.localizedDescription.UTF8String);
            exit(1);
        }
        tables = [dev newBufferWithBytes:&T length:sizeof T options:MTLResourceStorageModeShared];
    }

    id<MTLComputePipelineState> pipeline(const char *name) {
        NSError *err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            fprintf(stderr, "no kernel %s\n", name);
            exit(1);
        }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            fprintf(stderr, "pipeline %s: %s\n", name, err.localizedDescription.UTF8String);
            exit(1);
        }
        return p;
    }

    id<MTLBuffer> buffer(const void *data, size_t bytes) {
        return data ? [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared]
                    : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }

    // Runs `p` over n threads with the given buffers bound in order; waits.
    double run(id<MTLComputePipelineState> p, std::vector<id<MTLBuffer>> bufs, size_t n) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p];
        for (size_t i = 0; i < bufs.size(); i++) [enc setBuffer:bufs[i] offset:0 atIndex:i];
        NSUInteger w = p.threadExecutionWidth;
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
        [enc endEncoding];
        auto t0 = std::chrono::steady_clock::now();
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String);
            exit(1);
        }
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};

static int check_layout(Gpu &g) {
    std::vector<uint32_t> zero(2, 0);
    id<MTLBuffer> out = g.buffer(zero.data(), 8);
    g.run(g.pipeline("sizes_kernel"), {out}, 1);
    const uint32_t *s = (const uint32_t *)out.contents;
    if (s[0] != sizeof(Position) || s[1] != sizeof(Tables)) {
        fprintf(stderr, "layout differs: Position %u vs %zu, Tables %u vs %zu\n", s[0], sizeof(Position), s[1], sizeof(Tables));
        return 1;
    }
    return 0;
}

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

// Gate 1 on the GPU: each case's deepest depth, split on the host into its
// depth-2 subtrees, one GPU thread per subtree.
static int gpu_perft(Gpu &g) {
    std::vector<Position> roots;
    std::vector<int> depths;
    std::vector<size_t> first;
    for (const Case &c : CASES) {
        Position p;
        from_fen(T, c.fen, p);
        int d = (int)c.counts.size();
        first.push_back(roots.size());
        Move l1[MAX_MOVES], l2[MAX_MOVES];
        int n1 = generate(T, p, l1, false);
        for (int i = 0; i < n1; i++) {
            Position c1 = p;
            make_move(T, c1, l1[i]);
            int n2 = generate(T, c1, l2, false);
            for (int j = 0; j < n2; j++) {
                Position c2 = c1;
                make_move(T, c2, l2[j]);
                roots.push_back(c2);
                depths.push_back(d - 2);
            }
        }
    }
    first.push_back(roots.size());
    size_t n = roots.size();
    uint32_t count = (uint32_t)n;
    id<MTLBuffer> rb = g.buffer(roots.data(), n * sizeof(Position));
    id<MTLBuffer> db = g.buffer(depths.data(), n * sizeof(int));
    id<MTLBuffer> ob = g.buffer(nullptr, n * sizeof(u64));
    id<MTLBuffer> cb = g.buffer(&count, sizeof count);
    double s = g.run(g.pipeline("perft_kernel"), {g.tables, rb, db, ob, cb}, n);
    const u64 *out = (const u64 *)ob.contents;
    int bad = 0;
    u64 total = 0;
    for (size_t c = 0; c < CASES.size(); c++) {
        u64 sum = 0;
        for (size_t i = first[c]; i < first[c + 1]; i++) sum += out[i];
        total += sum;
        u64 want = CASES[c].counts.back();
        if (sum != want) {
            printf("MISMATCH %s depth %zu: %llu, want %llu\n", CASES[c].fen, CASES[c].counts.size(), (unsigned long long)sum,
                   (unsigned long long)want);
            bad++;
        }
    }
    printf("GPU perft: %s, %llu nodes in %.2f s (%.1f M/s, %zu threads)\n", bad ? "FAILED" : "all counts match",
           (unsigned long long)total, s, total / s / 1e6, n);
    return bad;
}

// Gate 2 on the GPU: network scores for a file of FENs, against the CPU.
static int gpu_eval(Gpu &g, const std::string &net_path, const std::string &fen_path) {
    HostNet net;
    std::string err;
    if (!load_net(net_path, net, err)) return fprintf(stderr, "%s\n", err.c_str()), 1;
    std::vector<Position> pos;
    std::ifstream in(fen_path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        Position p;
        if (!from_fen(T, line, p)) return fprintf(stderr, "bad fen %s\n", line.c_str()), 1;
        pos.push_back(p);
    }
    size_t n = pos.size();
    uint32_t count = (uint32_t)n;
    id<MTLBuffer> nc = g.buffer(&net.c, sizeof net.c);
    id<MTLBuffer> fw = g.buffer(net.ft_w.data(), net.ft_w.size() * 2);
    id<MTLBuffer> fb = g.buffer(net.ft_b.data(), net.ft_b.size() * 2);
    id<MTLBuffer> xw = g.buffer(net.x_w.data(), net.x_w.size());
    id<MTLBuffer> lw = g.buffer(net.l1_w.data(), net.l1_w.size());
    id<MTLBuffer> pb = g.buffer(pos.data(), n * sizeof(Position));
    id<MTLBuffer> ab = g.buffer(nullptr, n * 2 * NN_H * sizeof(i16));
    id<MTLBuffer> ob = g.buffer(nullptr, n * sizeof(int));
    id<MTLBuffer> cb = g.buffer(&count, sizeof count);
    id<MTLComputePipelineState> pl = g.pipeline("eval_kernel");
    id<MTLCommandBuffer> cmd = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pl];
    id<MTLBuffer> bufs[] = {g.tables, nc, fw, fb, xw, lw, pb, ab, ob, cb};
    for (int i = 0; i < 10; i++) [enc setBuffer:bufs[i] offset:0 atIndex:i];
    [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    auto t0 = std::chrono::steady_clock::now();
    [cmd commit];
    [cmd waitUntilCompleted];
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (cmd.error) return fprintf(stderr, "GPU error: %s\n", cmd.error.localizedDescription.UTF8String), 1;
    const int *out = (const int *)ob.contents;
    // The same core on this CPU.
    NetW W = host_weights(net);
    std::vector<i16> acc(2 * NN_H);
    u16 rows[512];
    int bad = 0;
    for (size_t i = 0; i < n; i++) {
        for (int persp = 0; persp < 2; persp++) acc_refresh(T, net.c, W, pos[i], persp, acc.data() + persp * NN_H, rows, 0, 1);
        int b = out_bucket(occ_of(pos[i]));
        i32 z[NN_L1];
        l1_partial(W, acc.data() + pos[i].stm * NN_H, acc.data() + (pos[i].stm ^ 1) * NN_H, b, z, 0, 1);
        int cpu = nn_tail(net.c, b, z);
        if (cpu != out[i] && bad++ < 5) printf("differs: %s GPU %d CPU %d\n", to_fen(pos[i]).c_str(), out[i], cpu);
    }
    printf("GPU eval: %zu positions, %d differ from the CPU (%.1f ms, full refresh each)\n", n, bad, s * 1000);
    // The search's own path: requests and nn_exec on the GPU (64 game slots).
    {
        id<MTLBuffer> gb = g.buffer(nullptr, 64 * sizeof(Game));
        id<MTLBuffer> ob2 = g.buffer(nullptr, n * sizeof(int));
        id<MTLComputePipelineState> p2 = g.pipeline("nnexec_eval_kernel");
        id<MTLCommandBuffer> c2 = [g.queue commandBuffer];
        id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
        [e2 setComputePipelineState:p2];
        id<MTLBuffer> b2[] = {g.tables, nc, fw, fb, xw, lw, pb, gb, ob2, cb};
        for (int i = 0; i < 10; i++) [e2 setBuffer:b2[i] offset:0 atIndex:i];
        [e2 dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e2 endEncoding];
        [c2 commit];
        [c2 waitUntilCompleted];
        const int *o2 = (const int *)ob2.contents;
        int bad2 = 0;
        for (size_t i = 0; i < n; i++) bad2 += o2[i] != out[i];
        printf("GPU nn_exec path: %zu positions, %d differ\n", n, bad2);
        bad += bad2;
    }
    for (size_t i = 0; i < 3 && i < n; i++) printf("  %d", out[i]);
    printf("\n");
    return bad != 0;
}

// Self-play on the GPU: `games` games at once, each launch advancing every
// game by `budget` nodes; finished games are appended to `out` (.games).
static int gpu_gen(Gpu &g, const std::string &net_path, const std::string &out_path, int games, u32 budget, double seconds, u32 nodes) {
    HostNet net;
    std::string err;
    if (!load_net(net_path, net, err)) return fprintf(stderr, "%s\n", err.c_str()), 1;
    // Layouts must agree between this host and the kernels.
    {
        std::vector<uint32_t> z(5, 0);
        id<MTLBuffer> o = g.buffer(z.data(), 20);
        g.run(g.pipeline("game_sizes_kernel"), {o}, 1);
        const uint32_t *v = (const uint32_t *)o.contents;
        if (v[0] != sizeof(Game) || v[1] != sizeof(DataGame) || v[2] != sizeof(DgConfig) || v[3] != sizeof(NetConst) || v[4] != sizeof(SharedHist))
            return fprintf(stderr, "layout differs: Game %u/%zu DataGame %u/%zu DgConfig %u/%zu NetConst %u/%zu\n", v[0], sizeof(Game), v[1],
                           sizeof(DataGame), v[2], sizeof(DgConfig), v[3], sizeof(NetConst)), 1;
    }
    DgConfig cfg = gen17_config(nodes);
    id<MTLBuffer> nc = g.buffer(&net.c, sizeof net.c);
    id<MTLBuffer> fw = g.buffer(net.ft_w.data(), net.ft_w.size() * 2);
    id<MTLBuffer> fb = g.buffer(net.ft_b.data(), net.ft_b.size() * 2);
    id<MTLBuffer> xw = g.buffer(net.x_w.data(), net.x_w.size());
    id<MTLBuffer> lw = g.buffer(net.l1_w.data(), net.l1_w.size());
    id<MTLBuffer> gb = g.buffer(nullptr, (size_t)games * sizeof(Game));
    id<MTLBuffer> db = g.buffer(nullptr, (size_t)games * sizeof(DataGame));
    size_t groups = ((size_t)games + 31) / 32;
    id<MTLBuffer> hb = g.buffer(nullptr, groups * sizeof(SharedHist));
    memset(hb.contents, 0, groups * sizeof(SharedHist));
    memset(gb.contents, 0, (size_t)games * sizeof(Game));
    memset(db.contents, 0, (size_t)games * sizeof(DataGame));
    DataGame *dg = (DataGame *)db.contents;
    u64 seed = (u64)std::chrono::steady_clock::now().time_since_epoch().count();
    for (int i = 0; i < games; i++) {
        dg[i].rng = seed + (u64)i * 0x9E3779B97F4A7C15ull;
        dg[i].state = DG_NEW;
    }
    id<MTLBuffer> cb = g.buffer(&cfg, sizeof cfg);
    id<MTLBuffer> bb = g.buffer(&budget, sizeof budget);
    uint32_t count = (uint32_t)games;
    id<MTLBuffer> kb = g.buffer(&count, sizeof count);
    id<MTLComputePipelineState> pl = g.pipeline("gen_kernel");
    FILE *out = fopen(out_path.c_str(), "ab");
    if (!out) return fprintf(stderr, "cannot open %s\n", out_path.c_str()), 1;
    printf("%d games at once, %u nodes per launch each, %.0f MB of game memory (+%.0f MB shared histories)\n", games, budget,
           (double)games * (sizeof(Game) + sizeof(DataGame)) / 1e6, (double)groups * sizeof(SharedHist) / 1e6);
    auto t0 = std::chrono::steady_clock::now();
    long done = 0, positions = 0, launches = 0;
    double gpu_s = 0, last_report = 0;
    std::vector<u8> buf;
    for (;;) {
        id<MTLCommandBuffer> cmd = [g.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pl];
        id<MTLBuffer> bufs[] = {g.tables, nc, fw, fb, xw, lw, gb, db, cb, bb, kb, hb};
        for (int i = 0; i < 12; i++) [enc setBuffer:bufs[i] offset:0 atIndex:i];
        [enc dispatchThreads:MTLSizeMake((games + 31) / 32 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        auto l0 = std::chrono::steady_clock::now();
        [cmd commit];
        [cmd waitUntilCompleted];
        gpu_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - l0).count();
        launches++;
        if (cmd.error) return fprintf(stderr, "GPU error: %s\n", cmd.error.localizedDescription.UTF8String), 1;
        buf.clear();
        for (int i = 0; i < games; i++) {
            if (dg[i].state != DG_OVER) continue;
            append_compact(dg[i], buf);
            for (u32 k = 0; k < dg[i].n; k++) positions += dg[i].scores[k] != SKIP_SCORE;
            done++;
            dg[i].state = DG_NEW;
        }
        if (!buf.empty()) {
            fwrite(buf.data(), 1, buf.size(), out);
            fflush(out);
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (s - last_report >= 10 || s >= seconds) {
            last_report = s;
            u64 made = 0, snodes = 0, searches = 0;
            for (int i = 0; i < games; i++) made += dg[i].made, snodes += (u64)dg[i].search_nodes, searches += dg[i].searches;
            // Rates over the last interval (all games start together, so the
            // first minutes are mostly openings).
            static u64 pm = 0, pn = 0;
            static double ps = 0;
            double dt = s - ps;
            printf("%6.0f s: %ld games done; last %.0f s: %.0f positions/s, %.2fM search nodes/s; %.0f nodes per search; %.0f ms per launch\n", s, done, dt,
                   (made - pm) / dt, (double)(snodes - pn) / dt / 1e6, searches ? (double)snodes / searches : 0.0, gpu_s / launches * 1000);
            pm = made, pn = snodes, ps = s;
            fflush(stdout);
        }
        if (s >= seconds) break;
    }
    fclose(out);
    return 0;
}

// Network-only throughput: prepared real requests replayed on the GPU.
static int gpu_nnbench(Gpu &g, const std::string &net_path, const std::string &fen_path, int games, u32 passes) {
    HostNet net;
    std::string err;
    if (!load_net(net_path, net, err)) return fprintf(stderr, "%s\n", err.c_str()), 1;
    std::vector<Position> pos;
    std::ifstream in(fen_path);
    std::string line;
    while (std::getline(in, line))
        if (!line.empty()) {
            Position p;
            if (from_fen(T, line, p)) pos.push_back(p);
        }
    id<MTLBuffer> gb = g.buffer(nullptr, (size_t)games * sizeof(Game));
    Game *gs = (Game *)gb.contents;
    memset(gs, 0, (size_t)games * sizeof(Game));
    u64 rows16 = 0, rows8 = 0;
    u64 seed = 12345;
    for (int i = 0; i < games; i++) {
        Game &gm = gs[i];
        Position p = pos[(size_t)i % pos.size()];
        Move list[MAX_MOVES];
        int n = generate(T, p, list, false);
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        Move m = list[(seed >> 33) % (u64)n];
        gm.pos[0] = p;
        Position c;
        make_child(T, net.c, gm, 0, p, m, c);  // fills ops[0..1] for ply 0 -> 1
        gm.eval_ply = 1;
        gm.eval_stm = c.stm;
        gm.eval_bucket = (u32)out_bucket(occ_of(c));
        gm.ops[1].pad_kind0 = gm.ops[0].kind;
        gm.ops[1].pad_kind1 = gm.ops[1].kind;
        for (int k = 0; k < 2; k++) rows16 += gm.ops[k].n16a + gm.ops[k].n16s, rows8 += gm.ops[k].n8a + gm.ops[k].n8s;
    }
    uint32_t count = (uint32_t)games;
    id<MTLBuffer> nc = g.buffer(&net.c, sizeof net.c);
    id<MTLBuffer> fw = g.buffer(net.ft_w.data(), net.ft_w.size() * 2);
    id<MTLBuffer> fb = g.buffer(net.ft_b.data(), net.ft_b.size() * 2);
    id<MTLBuffer> xw = g.buffer(net.x_w.data(), net.x_w.size());
    id<MTLBuffer> lw = g.buffer(net.l1_w.data(), net.l1_w.size());
    id<MTLBuffer> pb = g.buffer(&passes, sizeof passes);
    id<MTLBuffer> kb = g.buffer(&count, sizeof count);
    id<MTLComputePipelineState> pl = g.pipeline("nnbench_kernel");
    id<MTLCommandBuffer> cmd = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pl];
    [enc setBuffer:nc offset:0 atIndex:1];
    [enc setBuffer:fw offset:0 atIndex:2];
    [enc setBuffer:fb offset:0 atIndex:3];
    [enc setBuffer:xw offset:0 atIndex:4];
    [enc setBuffer:lw offset:0 atIndex:5];
    [enc setBuffer:gb offset:0 atIndex:6];
    [enc setBuffer:pb offset:0 atIndex:9];
    [enc setBuffer:kb offset:0 atIndex:10];
    [enc dispatchThreads:MTLSizeMake((games + 31) / 32 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    auto t0 = std::chrono::steady_clock::now();
    [cmd commit];
    [cmd waitUntilCompleted];
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (cmd.error) return fprintf(stderr, "GPU error: %s\n", cmd.error.localizedDescription.UTF8String), 1;
    double nodes = (double)games * passes;
    double bytes_per = (2.0 * rows16 * NN_H + 1.0 * rows8 * NN_H) / games + 2 * 2 * 2 * NN_H + 2 * 2 * NN_H + NN_L1 * NN_H;
    printf("network only, %d games: %.2fM node updates+scores/s; %.1f psq + %.1f extra rows per node (both sides); ~%.0f KB read per node -> %.0f GB/s\n",
           games, nodes / sec / 1e6, (double)rows16 / games, (double)rows8 / games, bytes_per / 1024, nodes * bytes_per / sec / 1e9);
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        build_tables(T);
        std::string dir = argc > 2 ? argv[2] : ".";
        Gpu g(dir);
        printf("device: %s\n", g.dev.name.UTF8String);
        if (check_layout(g)) return 1;
        std::string what = argc > 1 ? argv[1] : "perft";
        if (what == "perft") return gpu_perft(g);
        if (what == "eval" && argc > 4) return gpu_eval(g, argv[3], argv[4]);
        if (what == "nnbench" && argc > 4) return gpu_nnbench(g, argv[3], argv[4], argc > 5 ? atoi(argv[5]) : 4096, argc > 6 ? (u32)atoi(argv[6]) : 50);
        if (what == "gen" && argc > 4)
            return gpu_gen(g, argv[3], argv[4], argc > 5 ? atoi(argv[5]) : 256, argc > 6 ? (u32)atoi(argv[6]) : 2000,
                           argc > 7 ? atof(argv[7]) : 60, argc > 8 ? (u32)atoi(argv[8]) : 5000);
        fprintf(stderr, "unknown mode %s\n", what.c_str());
        return 1;
    }
}
