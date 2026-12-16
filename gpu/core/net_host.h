// Host side: reads a TF16-shaped network file (version 5, see src/nnue.rs
// `from_bytes`) into the constants and weight arrays the kernels use.
#pragma once
#include "nnue.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct HostNet {
    NetConst c;
    std::vector<i16> ft_w, ft_b;
    std::vector<i8> x_w, l1_w;
};

static bool load_net(const std::string &path, HostNet &net, std::string &err) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return err = "cannot open " + path, false;
    std::vector<u8> b;
    u8 buf[1 << 16];
    size_t got;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + got);
    fclose(f);
    auto word = [&](size_t i) { u32 v; memcpy(&v, &b[i], 4); return v; };
    if (b.size() < 104 || memcmp(b.data(), "HDXN", 4) != 0) return err = "not an IronRook network", false;
    u32 version = word(4), hidden = word(8), buckets = word(12), mirror = word(16) & 1, kb = word(20);
    u32 l1 = word(88), l2 = word(92), flags = word(96);
    if (version != 5 || hidden != NN_H || buckets != NN_OB || kb != 16 || l1 != NN_L1 || l2 != NN_L2)
        return err = "unsupported shape (need version 5, hidden 1024, 8 output buckets, 16 king buckets, L1 16, L2 32)", false;
    // Supported: threats / pairs / fifty-move inputs and L1 scales; not 8-bit
    // feature weights, dual or integer heads.
    if (flags & ~(2u | 4u | 8u | 16u)) return err = "unsupported network flags " + std::to_string(flags), false;
    NetConst &c = net.c;
    memset(&c, 0, sizeof c);
    memcpy(c.layout, &b[24], 64);
    c.mirror = mirror;
    c.threats = (flags & 2) != 0;
    c.pairs = (flags & 4) != 0;
    c.hm = (flags & 8) != 0;
    c.pair_base = c.threats ? X_THREAT_ROWS : 0;
    c.hm_base = c.pair_base + (c.pairs ? X_PAIR_ROWS : 0);
    c.rows = c.hm_base + (c.hm ? X_HM : 0);
    size_t inputs = (size_t)kb * NN_INPUTS;
    size_t at = 104;
    size_t want = at + 2 * (inputs * NN_H + NN_H) + (size_t)c.rows * NN_H + (size_t)NN_OB * NN_L1 * NN_H +
                  4 * NN_OB * (NN_L1 + NN_L2 * NN_L1 + NN_L2 + NN_L2 + 1) + ((flags & 16) ? 4 * NN_OB * NN_L1 : 0);
    if (b.size() != want) return err = "file is " + std::to_string(b.size()) + " bytes, expected " + std::to_string(want), false;
    net.ft_w.resize(inputs * NN_H);
    memcpy(net.ft_w.data(), &b[at], net.ft_w.size() * 2);
    at += net.ft_w.size() * 2;
    net.ft_b.resize(NN_H);
    memcpy(net.ft_b.data(), &b[at], NN_H * 2);
    at += NN_H * 2;
    net.x_w.resize((size_t)c.rows * NN_H);
    memcpy(net.x_w.data(), &b[at], net.x_w.size());
    at += net.x_w.size();
    net.l1_w.resize((size_t)NN_OB * NN_L1 * NN_H);
    memcpy(net.l1_w.data(), &b[at], net.l1_w.size());
    at += net.l1_w.size();
    auto floats = [&](float *dst, size_t n) {
        memcpy(dst, &b[at], n * 4);
        at += n * 4;
    };
    floats(&c.l1_b[0][0], NN_OB * NN_L1);
    if (flags & 16) {
        floats(&c.l1_s[0][0], NN_OB * NN_L1);
    } else {
        for (int i = 0; i < NN_OB; i++)
            for (int j = 0; j < NN_L1; j++) c.l1_s[i][j] = (float)(512.0 / (255.0 * 255.0 * 64.0));
    }
    floats(&c.l2_w[0][0][0], NN_OB * NN_L2 * NN_L1);
    floats(&c.l2_b[0][0], NN_OB * NN_L2);
    floats(&c.l3_w[0][0], NN_OB * NN_L2);
    floats(&c.l3_b[0], NN_OB);
    return true;
}

static NetW host_weights(const HostNet &n) {
    NetW w;
    w.ft_w = n.ft_w.data();
    w.ft_b = n.ft_b.data();
    w.x_w = n.x_w.data();
    w.l1_w = n.l1_w.data();
    return w;
}
