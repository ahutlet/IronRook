// Metal kernels. The host prepends gpu/core's headers to this file and
// compiles the result at run time (no offline Metal toolchain needed).

// Layout check: the host compares these with its own sizeof.
kernel void sizes_kernel(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        out[0] = sizeof(Position);
        out[1] = sizeof(Tables);
    }
}

// One perft per thread: roots[i] to depth depths[i].
kernel void perft_kernel(constant Tables &T [[buffer(0)]],
                         device const Position *roots [[buffer(1)]],
                         device const int *depths [[buffer(2)]],
                         device ulong *out [[buffer(3)]],
                         constant uint &count [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    Position r = roots[i];
    out[i] = perft(T, r, depths[i]);
}

// Network scores, one SIMD-group (32 threads) per position: each thread
// takes every 32nd accumulator lane, then L1's sums are added across the group.
kernel void eval_kernel(constant Tables &T [[buffer(0)]],
                        constant NetConst &N [[buffer(1)]],
                        device const short *ft_w [[buffer(2)]],
                        device const short *ft_b [[buffer(3)]],
                        device const char *x_w [[buffer(4)]],
                        device const char *l1_w [[buffer(5)]],
                        device const Position *positions [[buffer(6)]],
                        device short *accs [[buffer(7)]],
                        device int *out [[buffer(8)]],
                        constant uint &count [[buffer(9)]],
                        uint gid [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    if (gid >= count) return;
    NetW W;
    W.ft_w = ft_w;
    W.ft_b = ft_b;
    W.x_w = x_w;
    W.l1_w = l1_w;
    Position p = positions[gid];
    device short *acc = accs + (size_t)gid * 2 * NN_H;
    ushort rows[512];
    for (int persp = 0; persp < 2; persp++) acc_refresh(T, N, W, p, persp, acc + persp * NN_H, rows, (int)lane, 32);
    int b = out_bucket(occ_of(p));
    int z[NN_L1];
    l1_partial(W, acc + p.stm * NN_H, acc + (p.stm ^ 1) * NN_H, b, z, (int)lane, 32);
    for (int j = 0; j < NN_L1; j++) z[j] = simd_sum(z[j]);
    if (lane == 0) out[gid] = nn_tail(N, b, z);
}

kernel void game_sizes_kernel(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        out[0] = sizeof(Game);
        out[1] = sizeof(DataGame);
        out[2] = sizeof(DgConfig);
        out[3] = sizeof(NetConst) + sizeof(SharedHist) * 0;
        out[4] = sizeof(SharedHist);
    }
}

// Self-play: one game per thread. Each pass, every thread advances its own
// game's search until it posts a network request; then the SIMD-group's 32
// threads work through all of the group's requests together (coalesced
// rows, 32 lanes each). Each launch spends up to `budget` nodes per game.
// Finished games wait in DG_OVER until the host has written them out.
kernel void gen_kernel(constant Tables &T [[buffer(0)]],
                       constant NetConst &N [[buffer(1)]],
                       device const short *ft_w [[buffer(2)]],
                       device const short *ft_b [[buffer(3)]],
                       device const char *x_w [[buffer(4)]],
                       device const char *l1_w [[buffer(5)]],
                       device Game *games [[buffer(6)]],
                       device DataGame *dgs [[buffer(7)]],
                       constant DgConfig &cfg [[buffer(8)]],
                       constant uint &budget [[buffer(9)]],
                       constant uint &count [[buffer(10)]],
                       device SharedHist *shared [[buffer(11)]],
                       uint gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    device SharedHist &h = shared[gid / 32];
    NetW W;
    W.ft_w = ft_w;
    W.ft_b = ft_b;
    W.x_w = x_w;
    W.l1_w = l1_w;
    uint base = gid - lane;
    bool valid = gid < count;
    // `budget` counts real search nodes; the pass cap ends launches whose
    // games spend passes on network work only (openings).
    uint used = 0, passes = 0;
    for (;;) {
        passes++;
        if (valid && dgs[gid].state != DG_OVER && used < budget && !games[gid].pending)
            used += dg_step(T, N, games[gid], h, dgs[gid], cfg, budget - used);
        simdgroup_barrier(mem_flags::mem_device);
        for (uint k = 0; k < 32; k++) {
            uint gk = base + k;
            if (gk < count && games[gk].pending) nn_exec(N, W, games[gk], (int)lane, 32);
        }
        simdgroup_barrier(mem_flags::mem_device);
        bool finished = !valid || dgs[gid].state == DG_OVER || used >= budget || passes >= 4 * budget;
        if (simd_all(finished)) break;
    }
}

// Exactness check of the search's network path: every position gets its
// accumulators from requests (refresh) and its score from nn_exec, one game
// slot per SIMD-group, compared on the host with the CPU's scores.
kernel void nnexec_eval_kernel(constant Tables &T [[buffer(0)]],
                               constant NetConst &N [[buffer(1)]],
                               device const short *ft_w [[buffer(2)]],
                               device const short *ft_b [[buffer(3)]],
                               device const char *x_w [[buffer(4)]],
                               device const char *l1_w [[buffer(5)]],
                               device const Position *positions [[buffer(6)]],
                               device Game *games [[buffer(7)]],
                               device int *out [[buffer(8)]],
                               constant uint &count [[buffer(9)]],
                               uint gid [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    NetW W;
    W.ft_w = ft_w;
    W.ft_b = ft_b;
    W.x_w = x_w;
    W.l1_w = l1_w;
    device Game &g = games[gid];
    for (uint i = gid; i < count; i += 64) {
        Position p = positions[i];
        g.pos[0] = p;
        request_both_refresh(T, N, g, 0, p);
        request_eval(g, 0, p);
        simdgroup_barrier(mem_flags::mem_device);
        nn_exec(N, W, g, (int)lane, 32);
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0) out[i] = g.eval_result;
    }
}

// Network-only benchmark: game slots hold prepared requests (a real move's
// accumulator update for both sides, plus a score); each pass re-runs them,
// SIMD-group by SIMD-group as gen_kernel does. No search.
kernel void nnbench_kernel(constant NetConst &N [[buffer(1)]],
                           device const short *ft_w [[buffer(2)]],
                           device const short *ft_b [[buffer(3)]],
                           device const char *x_w [[buffer(4)]],
                           device const char *l1_w [[buffer(5)]],
                           device Game *games [[buffer(6)]],
                           constant uint &passes [[buffer(9)]],
                           constant uint &count [[buffer(10)]],
                           uint gid [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    NetW W;
    W.ft_w = ft_w;
    W.ft_b = ft_b;
    W.x_w = x_w;
    W.l1_w = l1_w;
    uint base = gid - lane;
    for (uint pass = 0; pass < passes; pass++) {
        for (uint k = 0; k < 32; k++) {
            uint gk = base + k;
            if (gk >= count) break;
            device Game &g = games[gk];
            u8 k0 = g.ops[1].pad_kind0, k1 = g.ops[1].pad_kind1;  // saved kinds
            simdgroup_barrier(mem_flags::mem_device);
            if (lane == 0) {
                g.ops[0].kind = k0;
                g.ops[1].kind = k1;
                g.eval_req = 1;
                g.pending = 1;
            }
            simdgroup_barrier(mem_flags::mem_device);
            nn_exec(N, W, g, (int)lane, 32);
        }
    }
}
