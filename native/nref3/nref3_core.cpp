// nref3_core.cpp — Pure-integer Byte-Backed 4-Bit Dual-MoE 2x Super-Resolution + RE2-Interlace Engine.
// 100% deterministic integer arithmetic: x86-64 scalar == ARM64 NEON SDOT (0 pixel diffs).
#include "nref3_core.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_NEON)
#include <arm_neon.h>
#define NREF3_ARM_SDOT 1
#endif

namespace {

// Exact arithmetic right shift (portable, zero UB on negative int64_t).
inline int64_t asr64(int64_t v, int sh) {
    return (v >= 0) ? (v >> sh) : ~((~v) >> sh);
}

inline int32_t asr32(int32_t v, int sh) {
    return (v >= 0) ? (v >> sh) : ~((~v) >> sh);
}

inline int8_t clamp_i8(int32_t v) {
    return static_cast<int8_t>(v < -128 ? -128 : (v > 127 ? 127 : v));
}

inline uint8_t clamp_u8(int32_t v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// Requantize Q20 -> optional LeakyReLU(0.125 = >> 3) -> int8 [-128, 127]
inline int8_t requant_q20_i8(int32_t acc, int32_t mult, int32_t bias, int leaky) {
    int64_t v = static_cast<int64_t>(acc) * static_cast<int64_t>(mult) + static_cast<int64_t>(bias);
    int32_t y = static_cast<int32_t>(asr64(v + (1LL << 19), 20));
    if (leaky && y < 0) y = asr32(y, 3);
    return clamp_i8(y);
}

inline int32_t requant_q20_i32(int32_t acc, int32_t mult, int32_t bias) {
    int64_t v = static_cast<int64_t>(acc) * static_cast<int64_t>(mult) + static_cast<int64_t>(bias);
    return static_cast<int32_t>(asr64(v + (1LL << 19), 20));
}

// Exact integer sigmoid LUT: idx = clamp(l0 - l1, -128, 128) + 128 -> round(64 / (1 + exp(-(idx-128)/16)))
static const uint8_t SIG_LUT[257] = {
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
     1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3,
     3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 7, 7,
     8, 8, 8, 9, 9,10,10,11,12,12,13,13,14,15,15,16,
    17,18,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
    32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,46,
    47,48,49,49,50,51,51,52,52,53,54,54,55,55,56,56,
    56,57,57,58,58,58,59,59,59,59,60,60,60,60,61,61,
    61,61,61,61,62,62,62,62,62,62,62,62,62,63,63,63,
    63,63,63,63,63,63,63,63,63,63,63,63,63,64,64,64,
    64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,
    64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,
    64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,
    64
};

inline uint16_t rd16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (uint16_t(p[1]) << 8));
}

inline int32_t rd32s(const uint8_t* p) {
    uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    int32_t out;
    std::memcpy(&out, &v, 4);
    return out;
}

template <typename Fn>
void par_rows(int H, int threads, const Fn& fn) {
    if (threads <= 1 || H <= 1) { fn(0, H); return; }
    int nt = std::min(threads, H);
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nt - 1));
    for (int t = 1; t < nt; ++t) {
        int y0 = (H * t) / nt;
        int y1 = (H * (t + 1)) / nt;
        pool.emplace_back([&, y0, y1]() { fn(y0, y1); });
    }
    fn(0, H / nt);
    for (auto& th : pool) th.join();
}

struct Layer {
    int ci = 0, co = 0, k = 0, groups = 1, leaky = 0;
    std::vector<int32_t> mult;
    std::vector<int32_t> bias;
    std::vector<int8_t> w;  // Unpacked byte-backed int4 weights [-8, 7]
};

// Exact integer 2x bilinear upsample matching nvc/nref_v2.py updown_np
void up2_exact_rows(const uint8_t* lr, int LH, int LW, uint8_t* hr, int y0, int y1) {
    const int HW = LW * 2;
    std::vector<int32_t> row_e(static_cast<size_t>(LW) * 3u);
    std::vector<int32_t> row_o(static_cast<size_t>(LW) * 3u);
    for (int y = y0; y < y1; ++y) {
        const int ym = (y > 0) ? y - 1 : 0;
        const int yp = (y + 1 < LH) ? y + 1 : LH - 1;
        const uint8_t* rc = lr + static_cast<size_t>(y) * LW * 3;
        const uint8_t* ru = lr + static_cast<size_t>(ym) * LW * 3;
        const uint8_t* rd = lr + static_cast<size_t>(yp) * LW * 3;
        for (int i = 0; i < LW * 3; ++i) {
            int32_t v = rc[i];
            row_e[static_cast<size_t>(i)] = (3 * v + ru[i] + 2) >> 2;
            row_o[static_cast<size_t>(i)] = (3 * v + rd[i] + 2) >> 2;
        }
        uint8_t* out0 = hr + static_cast<size_t>(y * 2) * HW * 3;
        uint8_t* out1 = hr + static_cast<size_t>(y * 2 + 1) * HW * 3;
        for (int x = 0; x < LW; ++x) {
            const int xm = (x > 0) ? x - 1 : 0;
            const int xp = (x + 1 < LW) ? x + 1 : LW - 1;
            for (int c = 0; c < 3; ++c) {
                int32_t e = row_e[static_cast<size_t>(x * 3 + c)];
                int32_t el = row_e[static_cast<size_t>(xm * 3 + c)];
                int32_t er = row_e[static_cast<size_t>(xp * 3 + c)];
                out0[(x * 2 + 0) * 3 + c] = clamp_u8((3 * e + el + 2) >> 2);
                out0[(x * 2 + 1) * 3 + c] = clamp_u8((3 * e + er + 2) >> 2);

                int32_t o = row_o[static_cast<size_t>(x * 3 + c)];
                int32_t ol = row_o[static_cast<size_t>(xm * 3 + c)];
                int32_t or_ = row_o[static_cast<size_t>(xp * 3 + c)];
                out1[(x * 2 + 0) * 3 + c] = clamp_u8((3 * o + ol + 2) >> 2);
                out1[(x * 2 + 1) * 3 + c] = clamp_u8((3 * o + or_ + 2) >> 2);
            }
        }
    }
}

// Fast 1x1 conv for Cin=32 (or Cin=16), groups=1 or 2, byte-backed int4 weights x int8 acts!
// Uses 4-pixel-batched ARM64 NEON SDOT (vdotq_s32) when available, bit-exact with scalar!
inline void pw_32_to_co_px4(const int8_t* x0, const int8_t* x1, const int8_t* x2, const int8_t* x3,
                            const int8_t* w, const int32_t* mult, const int32_t* bias,
                            int co, int leaky, int8_t* y0, int8_t* y1, int8_t* y2, int8_t* y3) {
#if defined(NREF3_ARM_SDOT)
    int8x16_t x0a = vld1q_s8(x0), x0b = vld1q_s8(x0 + 16);
    int8x16_t x1a = vld1q_s8(x1), x1b = vld1q_s8(x1 + 16);
    int8x16_t x2a = vld1q_s8(x2), x2b = vld1q_s8(x2 + 16);
    int8x16_t x3a = vld1q_s8(x3), x3b = vld1q_s8(x3 + 16);
    for (int o = 0; o < co; ++o) {
        const int8_t* wo = w + o * 32;
        int8x16_t wa = vld1q_s8(wo), wb = vld1q_s8(wo + 16);
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0a, wa), x0b, wb);
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x1a, wa), x1b, wb);
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x2a, wa), x2b, wb);
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x3a, wa), x3b, wb);
        int32x4_t s = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
        int32_t m = mult[o], b = bias[o];
        y0[o] = requant_q20_i8(vgetq_lane_s32(s, 0), m, b, leaky);
        y1[o] = requant_q20_i8(vgetq_lane_s32(s, 1), m, b, leaky);
        y2[o] = requant_q20_i8(vgetq_lane_s32(s, 2), m, b, leaky);
        y3[o] = requant_q20_i8(vgetq_lane_s32(s, 3), m, b, leaky);
    }
#else
    const int8_t* xs[4] = {x0, x1, x2, x3};
    int8_t* ys[4] = {y0, y1, y2, y3};
    for (int o = 0; o < co; ++o) {
        const int8_t* wo = w + o * 32;
        int32_t m = mult[o], b = bias[o];
        for (int k = 0; k < 4; ++k) {
            int32_t acc = 0;
            const int8_t* xp = xs[k];
            for (int i = 0; i < 32; ++i) acc += int32_t(xp[i]) * int32_t(wo[i]);
            ys[k][o] = requant_q20_i8(acc, m, b, leaky);
        }
    }
#endif
}

// Residual PW2 (groups=2, 32->32 per expert): y = requant_res(LeakyReLU(x_res + pw2(in)))
inline void pw2_res_32_px4(const int8_t* in0, const int8_t* in1, const int8_t* in2, const int8_t* in3,
                           const int8_t* r0, const int8_t* r1, const int8_t* r2, const int8_t* r3,
                           const int8_t* w, const int32_t* mult, const int32_t* bias, int32_t m_out_q16,
                           int8_t* y0, int8_t* y1, int8_t* y2, int8_t* y3) {
    auto finish = [&](int32_t acc, int32_t m, int32_t b, int8_t rv) -> int8_t {
        int32_t h = requant_q20_i32(acc, m, b);
        int32_t s = int32_t(rv) + h;
        if (s < 0) s = asr32(s, 3);
        int64_t q = static_cast<int64_t>(s) * static_cast<int64_t>(m_out_q16);
        return clamp_i8(static_cast<int32_t>(asr64(q + (1LL << 15), 16)));
    };
#if defined(NREF3_ARM_SDOT)
    int8x16_t x0a = vld1q_s8(in0), x0b = vld1q_s8(in0 + 16);
    int8x16_t x1a = vld1q_s8(in1), x1b = vld1q_s8(in1 + 16);
    int8x16_t x2a = vld1q_s8(in2), x2b = vld1q_s8(in2 + 16);
    int8x16_t x3a = vld1q_s8(in3), x3b = vld1q_s8(in3 + 16);
    for (int o = 0; o < 32; ++o) {
        const int8_t* wo = w + o * 32;
        int8x16_t wa = vld1q_s8(wo), wb = vld1q_s8(wo + 16);
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0a, wa), x0b, wb);
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x1a, wa), x1b, wb);
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x2a, wa), x2b, wb);
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x3a, wa), x3b, wb);
        int32x4_t s = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
        int32_t m = mult[o], b = bias[o];
        y0[o] = finish(vgetq_lane_s32(s, 0), m, b, r0[o]);
        y1[o] = finish(vgetq_lane_s32(s, 1), m, b, r1[o]);
        y2[o] = finish(vgetq_lane_s32(s, 2), m, b, r2[o]);
        y3[o] = finish(vgetq_lane_s32(s, 3), m, b, r3[o]);
    }
#else
    const int8_t* ins[4] = {in0, in1, in2, in3};
    const int8_t* rs[4] = {r0, r1, r2, r3};
    int8_t* ys[4] = {y0, y1, y2, y3};
    for (int o = 0; o < 32; ++o) {
        const int8_t* wo = w + o * 32;
        int32_t m = mult[o], b = bias[o];
        for (int k = 0; k < 4; ++k) {
            int32_t acc = 0;
            const int8_t* xp = ins[k];
            for (int i = 0; i < 32; ++i) acc += int32_t(xp[i]) * int32_t(wo[i]);
            ys[k][o] = finish(acc, m, b, rs[k][o]);
        }
    }
#endif
}

// Fast DW 3x3 for C=64 (w layout: [9][64])
void dw3x3_c64_rows(const int8_t* in, const Layer& L, int8_t* out, int H, int W, int y0, int y1) {
    const int8_t* wl = L.w.data();
    const int32_t* mult = L.mult.data();
    const int32_t* bias = L.bias.data();
    for (int y = y0; y < y1; ++y) {
        int ym = (y > 0) ? y - 1 : 0;
        int yp = (y + 1 < H) ? y + 1 : H - 1;
        for (int x = 0; x < W; ++x) {
            int xm = (x > 0) ? x - 1 : 0;
            int xp = (x + 1 < W) ? x + 1 : W - 1;
            const int8_t* p[9] = {
                in + (static_cast<size_t>(ym) * W + xm) * 64,
                in + (static_cast<size_t>(ym) * W + x ) * 64,
                in + (static_cast<size_t>(ym) * W + xp) * 64,
                in + (static_cast<size_t>(y ) * W + xm) * 64,
                in + (static_cast<size_t>(y ) * W + x ) * 64,
                in + (static_cast<size_t>(y ) * W + xp) * 64,
                in + (static_cast<size_t>(yp) * W + xm) * 64,
                in + (static_cast<size_t>(yp) * W + x ) * 64,
                in + (static_cast<size_t>(yp) * W + xp) * 64,
            };
            int8_t* dst = out + (static_cast<size_t>(y) * W + x) * 64;
#if defined(NREF3_ARM_SDOT)
            for (int c = 0; c < 64; c += 16) {
                int16x8_t s0 = vdupq_n_s16(0), s1 = vdupq_n_s16(0);
                for (int k = 0; k < 9; ++k) {
                    int8x16_t xv = vld1q_s8(p[k] + c);
                    int8x16_t wv = vld1q_s8(wl + k * 64 + c);
                    s0 = vmlal_s8(s0, vget_low_s8(xv), vget_low_s8(wv));
                    s1 = vmlal_high_s8(s1, xv, wv);
                }
                int16_t tmp[16];
                vst1q_s16(tmp, s0);
                vst1q_s16(tmp + 8, s1);
                for (int j = 0; j < 16; ++j)
                    dst[c + j] = requant_q20_i8(int32_t(tmp[j]), mult[c + j], bias[c + j], L.leaky);
            }
#else
            for (int c = 0; c < 64; ++c) {
                int32_t acc = 0;
                for (int k = 0; k < 9; ++k) acc += int32_t(p[k][c]) * int32_t(wl[k * 64 + c]);
                dst[c] = requant_q20_i8(acc, mult[c], bias[c], L.leaky);
            }
#endif
        }
    }
}

// Generic dense 3x3 conv (stem 3->32, router.0 32->16, head 32->12); w layout [co][9][ci]
void conv3x3_rows(const int8_t* in, const Layer& L, int8_t* out, int H, int W, int y0, int y1) {
    const int ci = L.ci, co = L.co;
    const int8_t* wl = L.w.data();
    const int32_t* mult = L.mult.data();
    const int32_t* bias = L.bias.data();
    for (int y = y0; y < y1; ++y) {
        int ym = (y > 0) ? y - 1 : 0;
        int yp = (y + 1 < H) ? y + 1 : H - 1;
        for (int x = 0; x < W; ++x) {
            int xm = (x > 0) ? x - 1 : 0;
            int xp = (x + 1 < W) ? x + 1 : W - 1;
            const int8_t* p[9] = {
                in + (static_cast<size_t>(ym) * W + xm) * ci,
                in + (static_cast<size_t>(ym) * W + x ) * ci,
                in + (static_cast<size_t>(ym) * W + xp) * ci,
                in + (static_cast<size_t>(y ) * W + xm) * ci,
                in + (static_cast<size_t>(y ) * W + x ) * ci,
                in + (static_cast<size_t>(y ) * W + xp) * ci,
                in + (static_cast<size_t>(yp) * W + xm) * ci,
                in + (static_cast<size_t>(yp) * W + x ) * ci,
                in + (static_cast<size_t>(yp) * W + xp) * ci,
            };
            int8_t* dst = out + (static_cast<size_t>(y) * W + x) * co;
            for (int o = 0; o < co; ++o) {
                const int8_t* wo = wl + static_cast<size_t>(o) * 9 * ci;
                int32_t acc = 0;
#if defined(NREF3_ARM_SDOT)
                if (ci == 32) {
                    int32x4_t va = vdupq_n_s32(0);
                    for (int k = 0; k < 9; ++k) {
                        const int8_t* pk = p[k];
                        const int8_t* wk = wo + k * 32;
                        va = vdotq_s32(va, vld1q_s8(pk), vld1q_s8(wk));
                        va = vdotq_s32(va, vld1q_s8(pk + 16), vld1q_s8(wk + 16));
                    }
                    acc = vaddvq_s32(va);
                } else
#endif
                {
                    for (int k = 0; k < 9; ++k) {
                        const int8_t* pk = p[k];
                        const int8_t* wk = wo + k * ci;
                        for (int i = 0; i < ci; ++i) acc += int32_t(pk[i]) * int32_t(wk[i]);
                    }
                }
                dst[o] = requant_q20_i8(acc, mult[o], bias[o], L.leaky);
            }
        }
    }
}

// Fast 16x16 integer block SAD MV search on 540p luma (+-6 px search range, diamond/2-step -> ~1.5 ms on phone!)
void estimate_block_mvs(const uint8_t* y_prev, const uint8_t* y_cur, int H, int W, int8_t* mv_out) {
    const int bh = (H + 15) / 16, bw = (W + 15) / 16;
    auto block_sad = [&](int y0, int x0, int dx, int dy) -> int32_t {
        int32_t sad = 0;
        for (int r = 0; r < 16; r += 2) {
            int cy = y0 + r; if (cy >= H) break;
            int py = std::clamp(cy - dy, 0, H - 1);
            const uint8_t* rc = y_cur + cy * W;
            const uint8_t* rp = y_prev + py * W;
            for (int c = 0; c < 16; c += 2) {
                int cx = x0 + c; if (cx >= W) break;
                int px = std::clamp(cx - dx, 0, W - 1);
                sad += std::abs(int32_t(rc[cx]) - int32_t(rp[px]));
            }
        }
        return sad;
    };
    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            int y0 = by * 16, x0 = bx * 16;
            int best_dx = 0, best_dy = 0;
            int32_t best_sad = block_sad(y0, x0, 0, 0);
            if (best_sad > 192) {
                // Coarse stride-2 search in [-6..+6]
                for (int dy = -6; dy <= 6; dy += 2) {
                    for (int dx = -6; dx <= 6; dx += 2) {
                        if (dx == 0 && dy == 0) continue;
                        int32_t s = block_sad(y0, x0, dx, dy);
                        if (s < best_sad) { best_sad = s; best_dx = dx; best_dy = dy; }
                    }
                }
                // Local +-1 refine
                int cx = best_dx, cy = best_dy;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        int32_t s = block_sad(y0, x0, cx + dx, cy + dy);
                        if (s < best_sad) { best_sad = s; best_dx = cx + dx; best_dy = cy + dy; }
                    }
                }
            }
            mv_out[(by * bw + bx) * 2 + 0] = static_cast<int8_t>(best_dx);
            mv_out[(by * bw + bx) * 2 + 1] = static_cast<int8_t>(best_dy);
        }
    }
}

}  // namespace

struct nref3_model {
    int c_exp = 32;
    int n_blocks = 2;
    int32_t m_b0_out_q16 = 65536;
    int32_t m_b1_out_q16 = 65536;
    int32_t m_mix_s_q16 = 65536;
    int32_t m_mix_out_q16 = 65536;
    std::vector<Layer> layers; // 11 layers in canonical V3_DualMoE_32 order
};

struct nref3_session {
    const nref3_model* m = nullptr;
    int lw = 0, lh = 0, hw = 0, hh = 0;
    int mode = NREF3_MODE_RE2_1IN2;
    int threads = 4;
    int frame_idx = 0;
    int reuse_gap = 0;
    bool has_prev = false;

    // Reusable scratch buffers (allocated ONCE per video!)
    std::vector<int8_t> x0_i8;     // [LH*LW*3]
    std::vector<int8_t> s_buf;     // [LH*LW*32]
    std::vector<int8_t> h0_buf;    // [LH*LW*64]
    std::vector<int8_t> h1_buf;    // [LH*LW*64]
    std::vector<int8_t> h2_buf;    // [LH*LW*64]
    std::vector<int8_t> r_buf;     // [LH*LW*16]
    std::vector<uint8_t> g0_buf;   // [LH*LW] router weight g0 in [0..64]
    std::vector<int8_t> mix_buf;   // [LH*LW*32]
    std::vector<int8_t> head_buf;  // [LH*LW*12]
    std::vector<uint8_t> base_hr;  // [HH*HW*3]

    // RE2 temporal detail cache
    std::vector<uint8_t> prev_lr;    // [LH*LW*3]
    std::vector<uint8_t> prev_y;     // [LH*LW]
    std::vector<uint8_t> cur_y;      // [LH*LW]
    std::vector<int8_t>  prev_det;   // [HH*HW*3] clamped [-128, 127]
    std::vector<int8_t>  cur_det;    // [HH*HW*3]
    std::vector<int8_t>  mv_blk;     // [((LH+15)/16)*((LW+15)/16)*2]
};

extern "C" {

nref3_model* nref3_load_mem(const uint8_t* data, size_t len) {
    if (!data || len < 32 || std::memcmp(data, "NREF3V01", 8) != 0) return nullptr;
    size_t pos = 8;
    int c_exp = rd16(data + pos); pos += 2;
    int n_blocks = rd16(data + pos); pos += 2;
    int n_layers = rd16(data + pos); pos += 2;
    pos += 2; // flags
    if (c_exp != 32 || n_blocks != 2 || n_layers != 11) return nullptr;

    auto* m = new nref3_model();
    m->c_exp = c_exp;
    m->n_blocks = n_blocks;
    m->m_b0_out_q16 = rd32s(data + pos); pos += 4;
    m->m_b1_out_q16 = rd32s(data + pos); pos += 4;
    m->m_mix_s_q16  = rd32s(data + pos); pos += 4;
    m->m_mix_out_q16 = rd32s(data + pos); pos += 4;
    m->layers.resize(static_cast<size_t>(n_layers));

    for (int l = 0; l < n_layers; ++l) {
        if (pos + 8 > len) { delete m; return nullptr; }
        Layer& L = m->layers[static_cast<size_t>(l)];
        L.ci = rd16(data + pos); pos += 2;
        L.co = rd16(data + pos); pos += 2;
        L.k = data[pos++];
        L.groups = data[pos++];
        L.leaky = data[pos++];
        pos++; // reserved
        if (L.groups <= 0 || (L.ci % L.groups) != 0) { delete m; return nullptr; }
        size_t n_w = static_cast<size_t>(L.co) * static_cast<size_t>(L.ci / L.groups) * static_cast<size_t>(L.k) * static_cast<size_t>(L.k);
        size_t n_packed = (n_w + 1u) / 2u;
        size_t need = static_cast<size_t>(L.co) * 8u + n_packed;
        if (pos + need > len) { delete m; return nullptr; }
        L.mult.resize(static_cast<size_t>(L.co));
        L.bias.resize(static_cast<size_t>(L.co));
        for (int o = 0; o < L.co; ++o) { L.mult[static_cast<size_t>(o)] = rd32s(data + pos); pos += 4; }
        for (int o = 0; o < L.co; ++o) { L.bias[static_cast<size_t>(o)] = rd32s(data + pos); pos += 4; }
        // Unpack 4-bit nibbles ONCE into byte-backed signed int8 [-8, 7]
        L.w.resize(n_w);
        for (size_t i = 0; i < n_w; ++i) {
            uint8_t byte = data[pos + (i >> 1)];
            uint8_t nib = (i & 1u) ? (byte >> 4) : (byte & 0x0Fu);
            L.w[i] = static_cast<int8_t>(int(nib) - 8);
        }
        pos += n_packed;
    }
    return m;
}

void nref3_free(nref3_model* m) { delete m; }

nref3_session* nref3_session_create(const nref3_model* m, int lr_w, int lr_h, int mode, int threads) {
    if (!m || lr_w <= 0 || lr_h <= 0) return nullptr;
    auto* s = new nref3_session();
    s->m = m;
    s->lw = lr_w; s->lh = lr_h;
    s->hw = lr_w * 2; s->hh = lr_h * 2;
    s->mode = mode;
    s->threads = std::max(1, threads);
    size_t npx = static_cast<size_t>(lr_w) * static_cast<size_t>(lr_h);
    size_t hpx = npx * 4u;
    s->x0_i8.resize(npx * 3u);
    s->s_buf.resize(npx * 32u);
    s->h0_buf.resize(npx * 64u);
    s->h1_buf.resize(npx * 64u);
    s->h2_buf.resize(npx * 64u);
    s->r_buf.resize(npx * 16u);
    s->g0_buf.resize(npx);
    s->mix_buf.resize(npx * 32u);
    s->head_buf.resize(npx * 12u);
    s->base_hr.resize(hpx * 3u);
    s->prev_lr.resize(npx * 3u);
    s->prev_y.resize(npx);
    s->cur_y.resize(npx);
    s->prev_det.resize(hpx * 3u);
    s->cur_det.resize(hpx * 3u);
    s->mv_blk.resize(static_cast<size_t>((lr_h + 15) / 16) * static_cast<size_t>((lr_w + 15) / 16) * 2u);
    return s;
}

void nref3_session_reset(nref3_session* s) {
    if (!s) return;
    s->frame_idx = 0;
    s->reuse_gap = 0;
    s->has_prev = false;
}

void nref3_session_destroy(nref3_session* s) { delete s; }

static void compute_luma(const uint8_t* rgb, uint8_t* y_out, int n_px) {
    for (int i = 0; i < n_px; ++i) {
        const uint8_t* p = rgb + i * 3;
        y_out[i] = static_cast<uint8_t>((int32_t(p[0]) * 77 + int32_t(p[1]) * 150 + int32_t(p[2]) * 29) >> 8);
    }
}

int nref3_session_upscale(nref3_session* s, const uint8_t* lr_rgb, uint8_t* out_hr) {
    if (!s || !s->m || !lr_rgb || !out_hr) return -1;
    const int LH = s->lh, LW = s->lw, HW = s->hw;
    const int npx = LH * LW;
    const int th = s->threads;
    const nref3_model& M = *s->m;

    // Step 0: exact integer up2_exact baseline + luma
    par_rows(LH, th, [&](int y0, int y1) {
        up2_exact_rows(lr_rgb, LH, LW, s->base_hr.data(), y0, y1);
    });
    compute_luma(lr_rgb, s->cur_y.data(), npx);

    // Decide whether to run RE2 temporal detail warp or full NRef v3 neural pass
    bool try_re2 = s->has_prev && (
        (s->mode == NREF3_MODE_RE2_1IN2 && (s->frame_idx & 1) == 1) ||
        (s->mode == NREF3_MODE_RE2_ADAPTIVE && s->reuse_gap < 4)
    );

    if (try_re2) {
        estimate_block_mvs(s->prev_y.data(), s->cur_y.data(), LH, LW, s->mv_blk.data());
        const int bw = (LW + 15) / 16;
        // Warp HR detail + confidence gate; track match count for adaptive mode
        std::vector<int32_t> good_counts(static_cast<size_t>(LH), 0);
        par_rows(LH, th, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                int by = y >> 4;
                int32_t gcnt = 0;
                for (int x = 0; x < LW; ++x) {
                    int bx = x >> 4;
                    int mvx = s->mv_blk[(by * bw + bx) * 2 + 0];
                    int mvy = s->mv_blk[(by * bw + bx) * 2 + 1];
                    int sx = std::clamp(x - mvx, 0, LW - 1);
                    int sy = std::clamp(y - mvy, 0, LH - 1);
                    const uint8_t* pc = lr_rgb + (y * LW + x) * 3;
                    const uint8_t* pp = s->prev_lr.data() + (sy * LW + sx) * 3;
                    int err = std::abs(int(pc[0]) - int(pp[0])) + std::abs(int(pc[1]) - int(pp[1])) + std::abs(int(pc[2]) - int(pp[2]));
                    if (err <= 28) gcnt++;
                    int w = (err <= 12) ? 16 : (err >= 44 ? 0 : (44 - err) >> 1);
                    for (int dy = 0; dy < 2; ++dy) {
                        int hy = y * 2 + dy, shy = sy * 2 + dy;
                        const uint8_t* b_row = s->base_hr.data() + (hy * HW + x * 2) * 3;
                        const int8_t*  d_row = s->prev_det.data() + (shy * HW + sx * 2) * 3;
                        uint8_t* o_row = out_hr + (hy * HW + x * 2) * 3;
                        int8_t*  cd_row = s->cur_det.data() + (hy * HW + x * 2) * 3;
                        for (int k = 0; k < 6; ++k) {
                            int d_eff = (w * int(d_row[k]) + 8) >> 4;
                            cd_row[k] = clamp_i8(d_eff);
                            o_row[k] = clamp_u8(int(b_row[k]) + d_eff);
                        }
                    }
                }
                good_counts[static_cast<size_t>(y)] = gcnt;
            }
        });
        int64_t tot_good = 0;
        for (int32_t g : good_counts) tot_good += g;
        bool accept = (s->mode == NREF3_MODE_RE2_1IN2) || (tot_good * 100 >= int64_t(npx) * 80);
        if (accept) {
            std::memcpy(s->prev_lr.data(), lr_rgb, static_cast<size_t>(npx) * 3u);
            s->prev_y.swap(s->cur_y);
            if (s->mode == NREF3_MODE_RE2_ADAPTIVE) s->prev_det.swap(s->cur_det);
            s->reuse_gap++;
            s->frame_idx++;
            return 0;
        }
    }

    // Full pure-integer NRef v3 W4A8 Dual-MoE pass!
    par_rows(LH, th, [&](int y0, int y1) {
        size_t i0 = static_cast<size_t>(y0) * LW * 3;
        size_t i1 = static_cast<size_t>(y1) * LW * 3;
        for (size_t i = i0; i < i1; ++i) s->x0_i8[i] = static_cast<int8_t>(int(lr_rgb[i]) - 128);
    });

    // Layer 0: stem (3 -> 32, 3x3)
    par_rows(LH, th, [&](int y0, int y1) { conv3x3_rows(s->x0_i8.data(), M.layers[0], s->s_buf.data(), LH, LW, y0, y1); });

    // Layer 8 & 9: router (32 -> 16 3x3 -> 2 1x1 -> g0 in [0..64])
    par_rows(LH, th, [&](int y0, int y1) {
        conv3x3_rows(s->s_buf.data(), M.layers[8], s->r_buf.data(), LH, LW, y0, y1);
        const Layer& R1 = M.layers[9];
        const int8_t* w0 = R1.w.data();
        const int8_t* w1 = R1.w.data() + 16;
        for (int y = y0; y < y1; ++y) {
            for (int x = 0; x < LW; ++x) {
                int p = y * LW + x;
                const int8_t* rp = s->r_buf.data() + p * 16;
                int32_t a0 = 0, a1 = 0;
                for (int i = 0; i < 16; ++i) { a0 += int32_t(rp[i]) * int32_t(w0[i]); a1 += int32_t(rp[i]) * int32_t(w1[i]); }
                int32_t l0 = requant_q20_i32(a0, R1.mult[0], R1.bias[0]);
                int32_t l1 = requant_q20_i32(a1, R1.mult[1], R1.bias[1]);
                int d = std::clamp(l0 - l1, -128, 128) + 128;
                s->g0_buf[static_cast<size_t>(p)] = SIG_LUT[d];
            }
        }
    });

    // Layer 1: split (32 -> 64, 1x1)
    par_rows(LH, th, [&](int y0, int y1) {
        const Layer& L = M.layers[1];
        int p0 = y0 * LW, p1 = y1 * LW;
        int p = p0;
        for (; p + 3 < p1; p += 4) {
            pw_32_to_co_px4(
                s->s_buf.data() + (p + 0) * 32, s->s_buf.data() + (p + 1) * 32,
                s->s_buf.data() + (p + 2) * 32, s->s_buf.data() + (p + 3) * 32,
                L.w.data(), L.mult.data(), L.bias.data(), 64, L.leaky,
                s->h0_buf.data() + (p + 0) * 64, s->h0_buf.data() + (p + 1) * 64,
                s->h0_buf.data() + (p + 2) * 64, s->h0_buf.data() + (p + 3) * 64);
        }
        for (; p < p1; ++p) {
            const int8_t* xp = s->s_buf.data() + p * 32;
            int8_t* yp = s->h0_buf.data() + p * 64;
            for (int o = 0; o < 64; ++o) {
                int32_t acc = 0;
                const int8_t* wo = L.w.data() + o * 32;
                for (int i = 0; i < 32; ++i) acc += int32_t(xp[i]) * int32_t(wo[i]);
                yp[o] = requant_q20_i8(acc, L.mult[o], L.bias[o], L.leaky);
            }
        }
    });

    // 2 Dual-Expert Interlaced Blocks (layers 2..4 and 5..7)
    const int32_t blk_mout[2] = {M.m_b0_out_q16, M.m_b1_out_q16};
    for (int b = 0; b < 2; ++b) {
        const Layer& Ldw = M.layers[static_cast<size_t>(2 + b * 3)];
        const Layer& Lpw1 = M.layers[static_cast<size_t>(3 + b * 3)];
        const Layer& Lpw2 = M.layers[static_cast<size_t>(4 + b * 3)];
        par_rows(LH, th, [&](int y0, int y1) { dw3x3_c64_rows(s->h0_buf.data(), Ldw, s->h1_buf.data(), LH, LW, y0, y1); });
        par_rows(LH, th, [&](int y0, int y1) {
            int p0 = y0 * LW, p1 = y1 * LW;
            int p = p0;
            for (; p + 3 < p1; p += 4) {
                // Expert 0 (ch 0..31) & Expert 1 (ch 32..63)
                for (int e = 0; e < 2; ++e) {
                    int off = e * 32;
                    pw_32_to_co_px4(
                        s->h1_buf.data() + (p + 0) * 64 + off, s->h1_buf.data() + (p + 1) * 64 + off,
                        s->h1_buf.data() + (p + 2) * 64 + off, s->h1_buf.data() + (p + 3) * 64 + off,
                        Lpw1.w.data() + e * 32 * 32, Lpw1.mult.data() + off, Lpw1.bias.data() + off, 32, Lpw1.leaky,
                        s->h2_buf.data() + (p + 0) * 64 + off, s->h2_buf.data() + (p + 1) * 64 + off,
                        s->h2_buf.data() + (p + 2) * 64 + off, s->h2_buf.data() + (p + 3) * 64 + off);
                    pw2_res_32_px4(
                        s->h2_buf.data() + (p + 0) * 64 + off, s->h2_buf.data() + (p + 1) * 64 + off,
                        s->h2_buf.data() + (p + 2) * 64 + off, s->h2_buf.data() + (p + 3) * 64 + off,
                        s->h0_buf.data() + (p + 0) * 64 + off, s->h0_buf.data() + (p + 1) * 64 + off,
                        s->h0_buf.data() + (p + 2) * 64 + off, s->h0_buf.data() + (p + 3) * 64 + off,
                        Lpw2.w.data() + e * 32 * 32, Lpw2.mult.data() + off, Lpw2.bias.data() + off, blk_mout[b],
                        s->h0_buf.data() + (p + 0) * 64 + off, s->h0_buf.data() + (p + 1) * 64 + off,
                        s->h0_buf.data() + (p + 2) * 64 + off, s->h0_buf.data() + (p + 3) * 64 + off);
                }
            }
            for (; p < p1; ++p) {
                for (int e = 0; e < 2; ++e) {
                    int off = e * 32;
                    const int8_t* x1p = s->h1_buf.data() + p * 64 + off;
                    int8_t* x2p = s->h2_buf.data() + p * 64 + off;
                    int8_t* x0p = s->h0_buf.data() + p * 64 + off;
                    for (int o = 0; o < 32; ++o) {
                        int32_t acc = 0;
                        const int8_t* wo = Lpw1.w.data() + (e * 32 + o) * 32;
                        for (int i = 0; i < 32; ++i) acc += int32_t(x1p[i]) * int32_t(wo[i]);
                        x2p[o] = requant_q20_i8(acc, Lpw1.mult[off + o], Lpw1.bias[off + o], Lpw1.leaky);
                    }
                    for (int o = 0; o < 32; ++o) {
                        int32_t acc = 0;
                        const int8_t* wo = Lpw2.w.data() + (e * 32 + o) * 32;
                        for (int i = 0; i < 32; ++i) acc += int32_t(x2p[i]) * int32_t(wo[i]);
                        int32_t h = requant_q20_i32(acc, Lpw2.mult[off + o], Lpw2.bias[off + o]);
                        int32_t sum = int32_t(x0p[o]) + h;
                        if (sum < 0) sum = asr32(sum, 3);
                        int64_t q = static_cast<int64_t>(sum) * static_cast<int64_t>(blk_mout[b]);
                        x0p[o] = clamp_i8(static_cast<int32_t>(asr64(q + (1LL << 15), 16)));
                    }
                }
            }
        });
    }

    // Mix experts with router g0/g1 + residual skip from stem s_buf -> mix_buf
    par_rows(LH, th, [&](int y0, int y1) {
        int p0 = y0 * LW, p1 = y1 * LW;
        for (int p = p0; p < p1; ++p) {
            int32_t g0 = s->g0_buf[static_cast<size_t>(p)];
            int32_t g1 = 64 - g0;
            const int8_t* e0 = s->h0_buf.data() + p * 64;
            const int8_t* e1 = e0 + 32;
            const int8_t* sp = s->s_buf.data() + p * 32;
            int8_t* dst = s->mix_buf.data() + p * 32;
            for (int c = 0; c < 32; ++c) {
                int32_t m_val = asr32(g0 * int32_t(e0[c]) + g1 * int32_t(e1[c]) + 32, 6);
                int32_t s_val = static_cast<int32_t>(asr64(static_cast<int64_t>(sp[c]) * M.m_mix_s_q16 + (1LL << 15), 16));
                int32_t sum = m_val + s_val;
                if (sum < 0) sum = asr32(sum, 3);
                int64_t q = static_cast<int64_t>(sum) * static_cast<int64_t>(M.m_mix_out_q16);
                dst[c] = clamp_i8(static_cast<int32_t>(asr64(q + (1LL << 15), 16)));
            }
        }
    });

    // Layer 10: head (32 -> 12, 3x3) + PixelShuffle 2x2 + add to up2_exact + cache HR detail!
    par_rows(LH, th, [&](int y0, int y1) {
        conv3x3_rows(s->mix_buf.data(), M.layers[10], s->head_buf.data(), LH, LW, y0, y1);
        for (int y = y0; y < y1; ++y) {
            for (int x = 0; x < LW; ++x) {
                // PyTorch PixelShuffle(2) channel order: ch = c*4 + dy*2 + dx
                const int8_t* d12 = s->head_buf.data() + (y * LW + x) * 12;
                for (int dy = 0; dy < 2; ++dy) {
                    int hy = y * 2 + dy;
                    for (int dx = 0; dx < 2; ++dx) {
                        int hx = x * 2 + dx;
                        size_t off = (static_cast<size_t>(hy) * HW + hx) * 3;
                        for (int c = 0; c < 3; ++c) {
                            int8_t dv = d12[c * 4 + dy * 2 + dx];
                            s->prev_det[off + c] = dv;
                            out_hr[off + c] = clamp_u8(int(s->base_hr[off + c]) + int(dv));
                        }
                    }
                }
            }
        }
    });

    std::memcpy(s->prev_lr.data(), lr_rgb, static_cast<size_t>(npx) * 3u);
    s->prev_y.swap(s->cur_y);
    s->has_prev = true;
    s->reuse_gap = 0;
    s->frame_idx++;
    return 1;
}

}  // extern "C"
