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
