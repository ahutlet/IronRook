// Portability layer: the chess core in gpu/core compiles unchanged as
// Metal Shading Language (Apple GPUs), CUDA (NVIDIA GPUs) and plain C++
// (the CPU, where it is tested against the Rust engine).
//
// Address spaces exist only in Metal; elsewhere these macros are empty:
//   THR  a thread's own memory (locals, the board, the search stack)
//   CST  read-only tables shared by every thread (attack tables)
//   DEV  device memory (network weights, game output)
#pragma once

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
typedef ulong u64;
typedef uint u32;
typedef ushort u16;
typedef uchar u8;
typedef long i64;
typedef int i32;
typedef short i16;
typedef char i8;
#define FN inline
#define THR thread
#define CST constant
#define DEV device
#define DEVC const device
#define CSTC constant
FN int popc(u64 b) { return (int)popcount(b); }
FN int lsb(u64 b) { return (int)ctz(b); }
FN int msb(u64 b) { return 63 - (int)clz(b); }

#elif defined(__CUDACC__)
#include <stdint.h>
typedef uint64_t u64;
typedef uint32_t u32;
typedef uint16_t u16;
typedef uint8_t u8;
typedef int64_t i64;
typedef int32_t i32;
typedef int16_t i16;
typedef int8_t i8;
#define FN __host__ __device__ __forceinline__
#define THR
#define CST
#define DEV
#define DEVC const
#define CSTC const
FN int popc(u64 b) {
#ifdef __CUDA_ARCH__
    return __popcll(b);
#else
    return __builtin_popcountll(b);
#endif
}
FN int lsb(u64 b) {
#ifdef __CUDA_ARCH__
    return __ffsll((long long)b) - 1;
#else
    return __builtin_ctzll(b);
#endif
}
FN int msb(u64 b) {
#ifdef __CUDA_ARCH__
    return 63 - __clzll((long long)b);
#else
    return 63 - __builtin_clzll(b);
#endif
}

#else
#include <cstdint>
typedef uint64_t u64;
typedef uint32_t u32;
typedef uint16_t u16;
typedef uint8_t u8;
typedef int64_t i64;
typedef int32_t i32;
typedef int16_t i16;
typedef int8_t i8;
#define FN static inline
#define THR
#define CST
#define DEV
#define DEVC const
#define CSTC const
FN int popc(u64 b) { return __builtin_popcountll(b); }
FN int lsb(u64 b) { return __builtin_ctzll(b); }
FN int msb(u64 b) { return 63 - __builtin_clzll(b); }
#endif

// 64-bit constants (Metal has no `long long`).
#if defined(__METAL_VERSION__)
#define C64(x) x##ul
#else
#define C64(x) x##ull
#endif

FN u64 bit(int sq) { return (u64)1 << sq; }

// Sum of an int over the threads sharing a game (identity on the CPU, where
// one thread does all the lanes).
#if defined(__METAL_VERSION__)
FN int lanes_sum(int x) { return simd_sum(x); }
#elif defined(__CUDA_ARCH__)
FN int lanes_sum(int x) {
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
#else
FN int lanes_sum(int x) { return x; }
#endif
FN int pop_lsb(THR u64 &b) {
    int s = lsb(b);
    b &= b - 1;
    return s;
}

// Colours, pieces and squares as in the Rust engine (src/types.rs): squares
// a1 = 0 .. h8 = 63, piece code = type * 2 + colour, 12 = empty.
#define WHITE 0
#define BLACK 1
#define PAWN 0
#define KNIGHT 1
#define BISHOP 2
#define ROOK 3
#define QUEEN 4
#define KING 5
#define NO_PIECE 12
#define NO_SQ 64

FN int make_piece(int color, int pt) { return pt * 2 + color; }
FN int piece_type(int p) { return p >> 1; }
FN int piece_color(int p) { return p & 1; }
FN int rank_of(int sq) { return sq >> 3; }
FN int file_of(int sq) { return sq & 7; }

// Moves: from (6) | to (6) | flag (4), the engine's encoding (src/types.rs).
typedef u16 Move;
#define MOVE_NULL ((Move)0)
#define F_QUIET 0
#define F_DOUBLE 1
#define F_KCASTLE 2
#define F_QCASTLE 3
#define F_CAPTURE 4
#define F_EP 5
#define F_PROMO 8
#define F_PROMO_CAP 12
FN Move mk_move(int from, int to, int flag) { return (Move)(from | (to << 6) | (flag << 12)); }
FN int m_from(Move m) { return m & 63; }
FN int m_to(Move m) { return (m >> 6) & 63; }
FN int m_flag(Move m) { return m >> 12; }
FN bool m_capture(Move m) { return (m_flag(m) & 4) != 0; }
FN bool m_promo(Move m) { return (m_flag(m) & 8) != 0; }
FN bool m_noisy(Move m) { return (m_flag(m) & 12) != 0; }
FN int m_promo_piece(Move m) { return (m_flag(m) & 3) + KNIGHT; }
