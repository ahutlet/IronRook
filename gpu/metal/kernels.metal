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
        out[3] = sizeof(NetConst);
    }
}

// Self-play: one SIMD-group (32 threads) per game, each launch advancing
// every game by up to `budget` nodes. Finished games wait in DG_OVER until
// the host has written them out and set them back to DG_NEW.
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
                       uint gid [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    if (gid >= count) return;
    device DataGame &d = dgs[gid];
    if (d.state == DG_OVER) return;
    NetW W;
    W.ft_w = ft_w;
    W.ft_b = ft_b;
    W.x_w = x_w;
    W.l1_w = l1_w;
    dg_step(T, N, W, games[gid], d, cfg, budget, (int)lane, 32);
}
