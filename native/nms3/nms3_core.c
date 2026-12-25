/* Portable Pure-C11 Fixed-Point Lossless Audio Core (.nms v3 / NAA00003)
 *
 * Architecture:
 *   - Frame-level Wasted-LSB right-shift detection + all-zero channel skip
 *   - Auto Stereo (L/R vs M/S) + Auto Pre-Diff (0 for <=50 kHz, 2 for >50 kHz)
 *   - Stage 1: Order-48 LPC (+ symmetric +-12 cross-channel on ch1), exact fixed-point
 *   - Stage 2: SILK-style Subframe Gliding Pitch LTP (5-tap lag per ~21-23ms subframe,
 *              delta-coded pitch contour + 1-bit voiced/unvoiced periodicity gate)
 *   - Stage 3: 2-Stage Cascaded Online Fixed-Point NLMS (16 fast + 48 slow taps, 0 hdr bytes)
 *   - Stage 4: 32-bit Context-Adaptive rANS with:
 *       * Precomputed exact integer CDF/LUT tables (ZERO floating-point in decoder)
 *       * Cross-channel |e0[t]| volatility context blending into ch1 scale (RD-gated)
 *       * Per-subframe Generalized-Gaussian tail shape + energy-class reseed (RD-gated)
 *   - Unified Reference Primitive: deterministic fixed-point 16-tap Kaiser-sinc warp
 *     + optional FIR-9 (ch x ch x 9) stereo/mono predictor (ZERO floating-point).
 */
#include "nms3_core.h"
#include "nms3_tables.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif

/* ===================== Constants ===================== */
#define NMS3_MAGIC_U32  0x3143334Eu /* "N3C1" LE */
#define NMS3_GHDR_SIZE  24u
#define NMS3_MAX_CH     8
#define NMS3_MAX_TAPS   96
#define NMS3_LTP_TAPS   5
#define NMS3_MAX_SUB    64
#define NMS3_NLMS_MAX   80
#define NMS3_HIST_PAD   64

#define RANS_BYTE_L     (1u << 23)

static const uint8_t XVOL_WEIGHTS[4] = {0u, 2u, 3u, 4u};

/* ===================== Portable Integer Helpers (Zero UB!) ===================== */
static inline uint16_t rd_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static inline uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}
static inline void wr_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}
static inline void wr_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline int64_t asr_i64(int64_t v, int sh) {
    return v >> sh;
}

static inline int32_t asr1_i32(int32_t v) {
    return v >> 1;
}

static inline int32_t add_u32_wrap(int32_t a, int32_t b) {
    return (int32_t)((uint32_t)a + (uint32_t)b);
}
static inline int32_t sub_u32_wrap(int32_t a, int32_t b) {
    return (int32_t)((uint32_t)a - (uint32_t)b);
}

static inline uint32_t zigzag_enc(int32_t v) {
    uint32_t u = (uint32_t)v;
    return (u << 1) ^ (uint32_t)(-(int32_t)(u >> 31));
}
static inline int32_t zigzag_dec(uint32_t u) {
    return (int32_t)((u >> 1) ^ (uint32_t)(-(int32_t)(u & 1u)));
}

static inline int32_t clamp_pred(int64_t p) {
    const int64_t lim = (1LL << 26);
    if (p > lim) return (int32_t)lim;
    if (p < -lim) return (int32_t)(-lim);
    return (int32_t)p;
}

static inline int32_t clamp_nlms_x(int32_t x) {
    const int32_t lim = (1 << 24);
    if (x > lim) return lim;
    if (x < -lim) return -lim;
    return x;
}

static inline int ilog2_u64(uint64_t v) {
    int b = 0;
    if (v >> 32) { v >>= 32; b += 32; }
    if (v >> 16) { v >>= 16; b += 16; }
    if (v >> 8)  { v >>= 8;  b += 8;  }
    if (v >> 4)  { v >>= 4;  b += 4;  }
    if (v >> 2)  { v >>= 2;  b += 2;  }
    if (v >> 1)  { b += 1; }
    return b;
}

static inline int ctz_u32(uint32_t v) {
    int c = 0;
    if (v == 0u) return 32;
    if ((v & 0xFFFFu) == 0u) { v >>= 16; c += 16; }
    if ((v & 0xFFu) == 0u)   { v >>= 8;  c += 8;  }
    if ((v & 0xFu) == 0u)    { v >>= 4;  c += 4;  }
    if ((v & 0x3u) == 0u)    { v >>= 2;  c += 2;  }
    if ((v & 0x1u) == 0u)    { c += 1; }
    return c;
}

/* Map 6-bit reseed scale index (0..63) -> Q8 EMA value (pure integer, 0.5-bit steps) */
static inline uint64_t reseed_idx_to_q8(uint8_t idx) {
    uint32_t half_step = (uint32_t)(idx & 1u);
    uint32_t shift = (uint32_t)(idx >> 1);
    if (shift > 30u) shift = 30u;
    /* base = 64 (= 0.25 in Q8) at idx=0; half step multiplies by ~1.414 (~181/128) */
    uint64_t base = 64ULL << shift;
    if (half_step) {
        return (base * 181ULL) >> 7;
    }
    return base;
}

/* ===================== Deterministic Integer rANS Model LUTs ===================== */
typedef struct {
    uint16_t cum[NMS3_Q_SYMS + 1];
    uint16_t freq[NMS3_Q_SYMS];
    uint8_t sym_lut[NMS3_PROB_SCALE];
} RansModel;

static RansModel g_rans_models[NMS3_N_SHAPES][NMS3_N_CTX];
static atomic_int g_rans_init_state = 0; /* 0=uninit, 1=initing, 2=ready */

static void ensure_rans_models(void) {
    if (atomic_load_explicit(&g_rans_init_state, memory_order_acquire) == 2) {
        return;
    }
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(
            &g_rans_init_state, &expected, 1, memory_order_acq_rel, memory_order_acquire)) {
        for (int sh = 0; sh < NMS3_N_SHAPES; sh++) {
            for (int c = 0; c < NMS3_N_CTX; c++) {
                RansModel *m = &g_rans_models[sh][c];
                uint16_t cum = 0;
                for (int q = 0; q < NMS3_Q_SYMS; q++) {
                    uint16_t fr = NMS3_RANS_FREQ[sh][c][q];
                    m->cum[q] = cum;
                    m->freq[q] = fr;
                    for (uint16_t s = 0; s < fr; s++) {
                        m->sym_lut[cum + s] = (uint8_t)q;
                    }
                    cum = (uint16_t)(cum + fr);
                }
                m->cum[NMS3_Q_SYMS] = cum;
            }
        }
        atomic_store_explicit(&g_rans_init_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_rans_init_state, memory_order_acquire) != 2) {
            /* spin briefly until one-time init finishes */
        }
    }
}

/* Exact integer context mapping (16 small k=0 + 8 eighth-bit large k>=1) */
static inline void get_ctx_and_k(uint64_t ema_u_q8, int *out_ctx, int *out_k) {
    if (ema_u_q8 < 4096ULL) {
        *out_k = 0;
        if (ema_u_q8 < 64ULL) {
            *out_ctx = 0;
        } else {
            int b = ilog2_u64(ema_u_q8); /* 6..11 */
            int frac = (int)((ema_u_q8 >> (b - 2)) & 3ULL);
            int qidx = (b - 6) * 4 + frac; /* 0..23 */
            int c = (qidx * 16) / 24;
            if (c > 15) c = 15;
            *out_ctx = c;
        }
    } else {
        uint64_t val = ema_u_q8 >> 8; /* >= 16 */
        int b = ilog2_u64(val);       /* >= 4 */
        int k = b - 3;                /* >= 1 */
        if (k > 24) k = 24;
        /* Top 3 fractional bits below MSB -> 8 eighth-bit phases! */
        int phase = (int)((val >> (b - 3)) & 7ULL);
        *out_k = k;
        *out_ctx = 16 + phase;
    }
}

/* Normalized cross-channel volatility blending (pure integer, overflow-safe) */
static inline uint64_t blend_xvol_scale(
    uint64_t scale_base,
    uint64_t ema_s,
    uint64_t u0_loc_q8,
    uint64_t ema0_s,
    uint8_t xvol_w
) {
    uint64_t num_a = u0_loc_q8;
    uint64_t num_b = ema_s;
    uint64_t den = ema0_s + 256ULL;
    /* Prevent uint64_t overflow on huge 24-bit spikes */
    while ((num_a > (1ULL << 31)) || (num_b > (1ULL << 31))) {
        num_a >>= 4;
        den = (den >> 4) + 1ULL;
        if (num_b > (1ULL << 31)) {
            num_b >>= 4;
            if (den > 16ULL) den >>= 4;
            else den = 1ULL;
        }
    }
    uint64_t xvol_q8 = (num_a * num_b) / den;
    if (xvol_q8 > (1ULL << 40)) xvol_q8 = (1ULL << 40);
    return ((uint64_t)(8u - xvol_w) * scale_base + (uint64_t)xvol_w * xvol_q8 + 4ULL) >> 3;
}

/* Shared exact-integer cross-channel volatility tracker (used identically by enc, dec, RD!) */
static inline uint64_t xvol_step_scale(
    uint64_t scale_base,
    uint64_t ema_s,
    const int32_t *e0_ref,
    int t,
    int N,
    uint64_t *ema0_f_io,
    uint64_t *ema0_s_io,
    uint8_t xvol_w
) {
    uint32_t u0_cur = zigzag_enc(e0_ref[t]);
    uint32_t u0_next = (t + 1 < N) ? zigzag_enc(e0_ref[t + 1]) : u0_cur;
    uint32_t u0_n2 = (t + 2 < N) ? zigzag_enc(e0_ref[t + 2]) : u0_next;
    uint64_t u0_q8 = ((uint64_t)u0_cur) << 8;
    uint64_t ef0 = (*ema0_f_io * 5ULL + u0_q8 * 2ULL + (((uint64_t)u0_next + (uint64_t)u0_n2) << 7) + 4ULL) >> 3;
    uint64_t es0 = (*ema0_s_io * 63ULL + u0_q8 + 32ULL) >> 6;
    *ema0_f_io = ef0;
    *ema0_s_io = es0;
    return blend_xvol_scale(scale_base, ema_s, ef0, es0, xvol_w);
}

/* ===================== 32-bit Bounds-Checked rANS Coder ===================== */
typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t pos;
    uint32_t state;
    int oom;
} RansEnc;

static int rans_enc_init(RansEnc *e, size_t cap) {
    if (cap < 1024u) cap = 1024u;
    e->buf = (uint8_t *)malloc(cap);
    if (!e->buf) {
        e->cap = 0;
        e->pos = 0;
        e->state = RANS_BYTE_L;
        e->oom = 1;
        return NMS3_ERR_NOMEM;
    }
    e->cap = cap;
    e->pos = cap;
    e->state = RANS_BYTE_L;
    e->oom = 0;
    return NMS3_OK;
}

static int rans_enc_grow(RansEnc *e, size_t need) {
    if (e->oom) return NMS3_ERR_NOMEM;
    if (e->pos >= need + 16u) return NMS3_OK;
    size_t used = e->cap - e->pos;
    size_t new_cap = e->cap * 2u;
    while (new_cap < used + need + 32u) new_cap *= 2u;
    uint8_t *nb = (uint8_t *)malloc(new_cap);
    if (!nb) {
        e->oom = 1;
        return NMS3_ERR_NOMEM;
    }
    memcpy(nb + new_cap - used, e->buf + e->pos, used);
    free(e->buf);
    e->buf = nb;
    e->pos = new_cap - used;
    e->cap = new_cap;
    return NMS3_OK;
}

static inline void rans_enc_put(RansEnc *e, uint32_t start, uint32_t freq) {
    if (e->pos < 24u) {
        if (rans_enc_grow(e, 24u) != NMS3_OK) return;
    }
    uint32_t x = e->state;
    uint32_t x_max = ((RANS_BYTE_L >> NMS3_PROB_BITS) << 8) * freq;
    while (x >= x_max) {
        e->buf[--e->pos] = (uint8_t)(x & 0xFFu);
        x >>= 8;
    }
    e->state = ((x / freq) << NMS3_PROB_BITS) + (x % freq) + start;
}

static inline void rans_enc_put_bits_lsb(RansEnc *e, uint32_t val, int nbits) {
    int chunks_b[4];
    uint32_t chunks_v[4];
    int nc = 0;
    int rem = nbits;
    int shift = 0;
    while (rem > 0) {
        int b = (rem > 12) ? 12 : rem;
        chunks_b[nc] = b;
        chunks_v[nc] = (val >> shift) & ((1u << b) - 1u);
        nc++;
        shift += b;
        rem -= b;
    }
    for (int ci = nc - 1; ci >= 0; ci--) {
        uint32_t freq = 1u << (NMS3_PROB_BITS - chunks_b[ci]);
        rans_enc_put(e, chunks_v[ci] * freq, freq);
    }
}

static int rans_enc_flush(RansEnc *e) {
    if (rans_enc_grow(e, 8u) != NMS3_OK) return NMS3_ERR_NOMEM;
    uint32_t x = e->state;
    e->buf[--e->pos] = (uint8_t)((x >> 24) & 0xFFu);
    e->buf[--e->pos] = (uint8_t)((x >> 16) & 0xFFu);
    e->buf[--e->pos] = (uint8_t)((x >> 8) & 0xFFu);
    e->buf[--e->pos] = (uint8_t)(x & 0xFFu);
    return e->oom ? NMS3_ERR_NOMEM : NMS3_OK;
}

typedef struct {
    const uint8_t *ptr;
    const uint8_t *end;
    uint32_t state;
    int err;
} RansDec;

static int rans_dec_init(RansDec *d, const uint8_t *buf, size_t len) {
    if (len < 4u) {
        d->ptr = buf;
        d->end = buf;
        d->state = 0u;
        d->err = 1;
        return NMS3_ERR_TRUNC;
    }
    d->state = rd_le32(buf);
    d->ptr = buf + 4u;
    d->end = buf + len;
    d->err = 0;
    return NMS3_OK;
}

static inline void rans_dec_renorm(RansDec *d) {
    uint32_t x = d->state;
    while (x < RANS_BYTE_L) {
        if (d->ptr >= d->end) {
            d->err = 1;
            d->state = RANS_BYTE_L;
            return;
        }
        x = (x << 8) | (uint32_t)(*d->ptr++);
    }
    d->state = x;
}

static inline uint32_t rans_dec_get(RansDec *d, const RansModel *m) {
    uint32_t slot = d->state & (NMS3_PROB_SCALE - 1u);
    uint32_t sym = m->sym_lut[slot];
    uint32_t start = m->cum[sym];
    uint32_t freq = m->freq[sym];
    d->state = freq * (d->state >> NMS3_PROB_BITS) + slot - start;
    rans_dec_renorm(d);
    return sym;
}

static inline uint32_t rans_dec_get_bits(RansDec *d, int nbits) {
    uint32_t acc = 0u;
    int shift = 0;
    int rem = nbits;
    while (rem > 0) {
        int b = (rem > 12) ? 12 : rem;
        uint32_t slot = d->state & (NMS3_PROB_SCALE - 1u);
        uint32_t v = slot >> (NMS3_PROB_BITS - b);
        uint32_t freq = 1u << (NMS3_PROB_BITS - b);
        d->state = freq * (d->state >> NMS3_PROB_BITS) + (slot - v * freq);
        rans_dec_renorm(d);
        acc |= (v << shift);
        shift += b;
        rem -= b;
    }
    return acc;
}

/* ===================== ByteVec Output Buffer ===================== */
typedef struct {
    uint8_t *data;
    size_t size;
    size_t cap;
    int oom;
} ByteVec;

static int bv_init(ByteVec *v, size_t cap) {
    if (cap < 256u) cap = 256u;
    v->data = (uint8_t *)malloc(cap);
    if (!v->data) {
        v->size = 0;
        v->cap = 0;
        v->oom = 1;
        return NMS3_ERR_NOMEM;
    }
    v->size = 0;
    v->cap = cap;
    v->oom = 0;
    return NMS3_OK;
}

static int bv_push(ByteVec *v, const void *src, size_t n) {
    if (v->oom) return NMS3_ERR_NOMEM;
    if (n == 0u) return NMS3_OK;
    if (v->size + n > v->cap) {
        size_t ncap = v->cap;
        while (ncap < v->size + n) ncap *= 2u;
        uint8_t *nd = (uint8_t *)realloc(v->data, ncap);
        if (!nd) {
            v->oom = 1;
            return NMS3_ERR_NOMEM;
        }
        v->data = nd;
        v->cap = ncap;
    }
    memcpy(v->data + v->size, src, n);
    v->size += n;
    return NMS3_OK;
}

static int bv_push_u8(ByteVec *v, uint8_t b) { return bv_push(v, &b, 1u); }
static int bv_push_le16(ByteVec *v, uint16_t x) {
    uint8_t tmp[2];
    wr_le16(tmp, x);
    return bv_push(v, tmp, 2u);
}
static int bv_push_le32(ByteVec *v, uint32_t x) {
    uint8_t tmp[4];
    wr_le32(tmp, x);
    return bv_push(v, tmp, 4u);
}

/* ===================== Exact Fixed-Point Online NLMS (Shared Enc/Dec!) ===================== */
typedef struct {
    int n_self;
    int cross_r;
    int n_cross;
    int n_total;
    int mu_q16;
    int32_t w_self[NMS3_NLMS_MAX];  /* reversed order: w_self[i] multiplies hist[t - n_self + i] */
    int32_t w_cross[NMS3_NLMS_MAX]; /* forward order: w_cross[k] multiplies ref[t - cross_r + k] */
    int64_t energy;
    int64_t cur_en_self;            /* exact O(1) sliding-window sum of squares of self taps */
    int64_t cur_en_cross;           /* exact O(1) sliding-window sum of squares of cross taps */
} NlmsState;

static void nlms_init(NlmsState *st, int n_self, int cross_r, int mu_q16, const int32_t *ref_pad) {
    memset(st, 0, sizeof(*st));
    st->n_self = n_self;
    st->cross_r = cross_r;
    st->n_cross = (cross_r >= 0) ? (2 * cross_r + 1) : 0;
    st->n_total = n_self + st->n_cross;
    st->mu_q16 = mu_q16;
    st->energy = 0;
    st->cur_en_self = 0;
    st->cur_en_cross = 0;
    if (st->n_cross > 0 && ref_pad != NULL) {
        /* Pre-seed sliding cross energy for t = -1 so advancing to t = 0 is exact O(1)! */
        const int32_t *rp = ref_pad + NMS3_HIST_PAD - 1 - cross_r;
        int64_t ec = 0;
        for (int i = 0; i < st->n_cross; i++) {
            int64_t xv = (int64_t)rp[i];
            ec += xv * xv;
        }
        st->cur_en_cross = ec;
    }
}

/* Note: self_pad has NMS3_HIST_PAD zero samples BEFORE index 0;
 * ref_pad has NMS3_HIST_PAD zero samples BEFORE index 0 and AFTER index N-1!
 * Zero branches inside the inner dot-product and weight-update loops!
 */
static inline int32_t nlms_predict_padded(
    const NlmsState *st,
    const int32_t *self_pad,
    int t,
    const int32_t *ref_pad
) {
    int64_t sum = 0;
    const int ns = st->n_self;
    const int32_t *sp = self_pad + NMS3_HIST_PAD + t - ns;
    const int32_t *ws = st->w_self;
    for (int i = 0; i < ns; i++) {
        sum += (int64_t)ws[i] * (int64_t)sp[i];
    }
    if (st->n_cross > 0 && ref_pad != NULL) {
        const int nc = st->n_cross;
        const int32_t *rp = ref_pad + NMS3_HIST_PAD + t - st->cross_r;
        const int32_t *wc = st->w_cross;
        for (int i = 0; i < nc; i++) {
            sum += (int64_t)wc[i] * (int64_t)rp[i];
        }
    }
    return clamp_pred((sum + 32768LL) >> 16);
}

static inline void nlms_update_padded(
    NlmsState *st,
    const int32_t *self_pad,
    int t,
    const int32_t *ref_pad,
    int32_t err
) {
    int64_t ec = (int64_t)err;
    if (ec > (1LL << 23)) ec = (1LL << 23);
    if (ec < -(1LL << 23)) ec = -(1LL << 23);

    const int ns = st->n_self;
    const int32_t *sp = self_pad + NMS3_HIST_PAD + t - ns;
    /* Exact O(1) sliding energy for self_pad[t - ns .. t - 1] */
    int64_t en = st->cur_en_self;

    const int nc = (ref_pad != NULL) ? st->n_cross : 0;
    const int32_t *rp = (nc > 0) ? (ref_pad + NMS3_HIST_PAD + t - st->cross_r) : NULL;
    if (nc > 0) {
        int64_t old_r = (int64_t)rp[-1];
        int64_t new_r = (int64_t)rp[nc - 1];
        st->cur_en_cross += new_r * new_r - old_r * old_r;
        en += st->cur_en_cross;
    }

    st->energy = (st->energy * 3LL + en) >> 2;
    int64_t denom = (en > st->energy ? en : st->energy) + 2048LL;

    /* Exact integer division, zero negative left shift */
    int64_t step = (((int64_t)st->mu_q16 * ec) * 65536LL) / denom;
    if (step > (1LL << 28)) step = (1LL << 28);
    if (step < -(1LL << 28)) step = -(1LL << 28);

    int32_t *ws = st->w_self;
    for (int i = 0; i < ns; i++) {
        int64_t dw = (step * (int64_t)sp[i]) >> 16;
        int64_t wi = (int64_t)ws[i];
        int64_t nw = wi + dw - (wi >> 13);
        if (nw > 262144LL) nw = 262144LL;
        if (nw < -262144LL) nw = -262144LL;
        ws[i] = (int32_t)nw;
    }
    if (nc > 0) {
        int32_t *wc = st->w_cross;
        for (int i = 0; i < nc; i++) {
            int64_t dw = (step * (int64_t)rp[i]) >> 16;
            int64_t wi = (int64_t)wc[i];
            int64_t nw = wi + dw - (wi >> 13);
            if (nw > 262144LL) nw = 262144LL;
            if (nw < -262144LL) nw = -262144LL;
            wc[i] = (int32_t)nw;
        }
    }

    /* Advance self sliding window energy to include self_pad[t] and drop self_pad[t - ns] */
    int64_t old_s = (int64_t)sp[0];
    int64_t new_s = (int64_t)sp[ns];
    st->cur_en_self += new_s * new_s - old_s * old_s;
}

/* ===================== Frame & Channel Header Structures ===================== */
typedef struct {
    uint8_t base_shape;
    uint8_t ltp_en;
    uint8_t ltp_legacy;
    uint8_t use_sub_shape;
    uint8_t use_sub_reseed;
    uint8_t q_bits;
    uint8_t n_taps;
    int16_t w_lpc[NMS3_MAX_TAPS];

    /* Legacy single frame-level LTP */
    uint16_t legacy_lag;
    int16_t legacy_w_ltp[NMS3_LTP_TAPS];

    /* SILK-style subframe gliding pitch LTP */
    uint64_t voiced_mask;
    uint16_t sub_lag[NMS3_MAX_SUB];
    int8_t sub_w_ltp[NMS3_MAX_SUB][NMS3_LTP_TAPS];

    /* Per-subframe rANS tail shape & energy-class reseed */
    uint8_t sub_shape[NMS3_MAX_SUB];
    uint64_t reseed_mask;
    uint8_t reseed_idx[NMS3_MAX_SUB];
} ChanHdr;

typedef struct {
    uint8_t stereo_ms;
    uint8_t pre_diff;
    uint8_t xvol_alpha; /* 0..3 -> XVOL_WEIGHTS[] / 8 */
    uint8_t wasted_lsb[NMS3_MAX_CH];
    uint8_t zero_mask;
    ChanHdr ch[NMS3_MAX_CH];
} FrameHdr;

typedef struct {
    int lpc_order;
    int cross_radius;
    int sub_len;
    int nlms_mode;
    int nlms1_taps;
    int nlms1_mu_q16;
    int nlms2_taps;
    int nlms2_mu_q16;
} CoreCfg;

/* ===================== Shared Exact Fixed-Point Predict / Inverse ===================== */
static void apply_pre_diff(int32_t *x, int N, int d) {
    for (int pass = 0; pass < d; pass++) {
        for (int t = N - 1; t >= 1; t--) {
            x[t] = sub_u32_wrap(x[t], x[t - 1]);
        }
    }
}

static void undo_pre_diff(int32_t *x, int N, int d) {
    for (int pass = 0; pass < d; pass++) {
        for (int t = 1; t < N; t++) {
            x[t] = add_u32_wrap(x[t], x[t - 1]);
        }
    }
}

static void predict_lpc_stage_enc(
    const int32_t *x,
    const int32_t *x_ref,
    int N,
    int order,
    int cross_r,
    const ChanHdr *ch_hdr,
    int32_t *r1_out
) {
    int qb = ch_hdr->q_bits;
    int64_t half = (qb > 0) ? (1LL << (qb - 1)) : 0LL;
    int n_cross = (x_ref != NULL && cross_r >= 0) ? (2 * cross_r + 1) : 0;
    const int16_t *w = ch_hdr->w_lpc;
    int eff_order = (int)ch_hdr->n_taps - n_cross;
    if (eff_order < 0) eff_order = 0;
    if (eff_order > order) eff_order = order;

    for (int t = 0; t < N; t++) {
        int64_t sum = 0;
        int lim = (t < eff_order) ? t : eff_order;
        for (int i = 0; i < lim; i++) {
            sum += (int64_t)w[i] * (int64_t)x[t - 1 - i];
        }
        if (n_cross > 0) {
            const int16_t *wc = w + eff_order;
            for (int kr = -cross_r; kr <= cross_r; kr++) {
                int idx = t + kr;
                if (idx >= 0 && idx < N) {
                    sum += (int64_t)wc[kr + cross_r] * (int64_t)x_ref[idx];
                }
            }
        }
        int32_t p = clamp_pred(asr_i64(sum + half, qb));
        r1_out[t] = sub_u32_wrap(x[t], p);
    }
}

static void predict_ltp_stage_enc(
    const int32_t *r1,
    int N,
    int sub_len,
    const ChanHdr *ch_hdr,
    int32_t *r2_out
) {
    if (!ch_hdr->ltp_en) {
        memcpy(r2_out, r1, (size_t)N * sizeof(int32_t));
        return;
    }
    if (ch_hdr->ltp_legacy) {
        int lag = (int)ch_hdr->legacy_lag;
        const int16_t *wl = ch_hdr->legacy_w_ltp;
        for (int t = 0; t < N; t++) {
            int32_t p = 0;
            if (t >= lag + 2) {
                int64_t sum = 0;
                for (int kt = 0; kt < NMS3_LTP_TAPS; kt++) {
                    sum += (int64_t)wl[kt] * (int64_t)r1[t - lag - 2 + kt];
                }
                p = clamp_pred(asr_i64(sum + 2048LL, 12));
            }
            r2_out[t] = sub_u32_wrap(r1[t], p);
        }
        return;
    }
    int n_sub = (N + sub_len - 1) / sub_len;
    for (int sf = 0; sf < n_sub; sf++) {
        int s0 = sf * sub_len;
        int s1 = s0 + sub_len;
        if (s1 > N) s1 = N;
        if (((ch_hdr->voiced_mask >> sf) & 1ULL) == 0ULL) {
            memcpy(r2_out + s0, r1 + s0, (size_t)(s1 - s0) * sizeof(int32_t));
            continue;
        }
        int lag = (int)ch_hdr->sub_lag[sf];
        const int8_t *wl = ch_hdr->sub_w_ltp[sf];
        for (int t = s0; t < s1; t++) {
            int32_t p = 0;
            if (t >= lag + 2) {
                int64_t sum = (int64_t)wl[0] * (int64_t)r1[t - lag - 2]
                            + (int64_t)wl[1] * (int64_t)r1[t - lag - 1]
                            + (int64_t)wl[2] * (int64_t)r1[t - lag]
                            + (int64_t)wl[3] * (int64_t)r1[t - lag + 1]
                            + (int64_t)wl[4] * (int64_t)r1[t - lag + 2];
                p = clamp_pred(asr_i64(sum + 32LL, 6));
            }
            r2_out[t] = sub_u32_wrap(r1[t], p);
        }
    }
}

static int predict_nlms_stage_enc(
    const int32_t *r2,
    const int32_t *r1_ref,
    int N,
    const CoreCfg *cfg,
    int32_t *e_out
) {
    if (cfg->nlms_mode <= 0) {
        memcpy(e_out, r2, (size_t)N * sizeof(int32_t));
        return NMS3_OK;
    }
    size_t pad_len = (size_t)N + 2u * NMS3_HIST_PAD;
    int32_t *buf_a = (int32_t *)calloc(pad_len, sizeof(int32_t));
    int32_t *buf_b = (cfg->nlms_mode >= 2) ? (int32_t *)calloc(pad_len, sizeof(int32_t)) : NULL;
    int32_t *ref_pad = (r1_ref != NULL) ? (int32_t *)calloc(pad_len, sizeof(int32_t)) : NULL;
    if (!buf_a || (cfg->nlms_mode >= 2 && !buf_b) || (r1_ref != NULL && !ref_pad)) {
        free(buf_a);
        free(buf_b);
        free(ref_pad);
        return NMS3_ERR_NOMEM;
    }
    if (ref_pad) {
        for (int t = 0; t < N; t++) ref_pad[NMS3_HIST_PAD + t] = clamp_nlms_x(r1_ref[t]);
    }

    NlmsState st1;
    nlms_init(&st1, cfg->nlms1_taps, (ref_pad != NULL ? 4 : -1), cfg->nlms1_mu_q16, ref_pad);
    int32_t *r3_dst = (cfg->nlms_mode >= 2) ? (buf_b + NMS3_HIST_PAD) : e_out;
    for (int t = 0; t < N; t++) {
        int32_t p = nlms_predict_padded(&st1, buf_a, t, ref_pad);
        int32_t err = sub_u32_wrap(r2[t], p);
        if (cfg->nlms_mode >= 2) {
            r3_dst[t] = clamp_nlms_x(err);
            e_out[t] = err; /* hold exact r3 temporarily in e_out */
        } else {
            e_out[t] = err;
        }
        buf_a[NMS3_HIST_PAD + t] = clamp_nlms_x(r2[t]);
        nlms_update_padded(&st1, buf_a, t, ref_pad, err);
    }

    if (cfg->nlms_mode >= 2) {
        NlmsState st2;
        nlms_init(&st2, cfg->nlms2_taps, (ref_pad != NULL ? 6 : -1), cfg->nlms2_mu_q16, ref_pad);
        for (int t = 0; t < N; t++) {
            int32_t r3_val = e_out[t];
            int32_t p = nlms_predict_padded(&st2, buf_b, t, ref_pad);
            int32_t err = sub_u32_wrap(r3_val, p);
            e_out[t] = err;
            /* buf_b already holds clamp_nlms_x(r3_val) at index NMS3_HIST_PAD + t,
             * and nlms_predict/update only read indices < t, so exact causal order holds!
             */
            nlms_update_padded(&st2, buf_b, t, ref_pad, err);
        }
    }

    free(buf_a);
    free(buf_b);
    free(ref_pad);
    return NMS3_OK;
}

static int predict_channel_decode(
    const int32_t *e_in,
    const int32_t *x_ref,
    const int32_t *r1_ref,
    int N,
    int order,
    int cross_r,
    const ChanHdr *ch_hdr,
    const CoreCfg *cfg,
    int32_t *r1_out,
    int32_t *x_out
) {
    int32_t *r2 = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    if (!r2) return NMS3_ERR_NOMEM;

    /* Inverse Stage 3: 2-Stage or 1-Stage Online NLMS */
    if (cfg->nlms_mode >= 1) {
        size_t pad_len = (size_t)N + 2u * NMS3_HIST_PAD;
        int32_t *buf_a = (int32_t *)calloc(pad_len, sizeof(int32_t));
        int32_t *buf_b = (cfg->nlms_mode >= 2) ? (int32_t *)calloc(pad_len, sizeof(int32_t)) : NULL;
        int32_t *r3_exact = (cfg->nlms_mode >= 2) ? (int32_t *)malloc((size_t)N * sizeof(int32_t)) : NULL;
        int32_t *ref_pad = (r1_ref != NULL) ? (int32_t *)calloc(pad_len, sizeof(int32_t)) : NULL;
        if (!buf_a || (cfg->nlms_mode >= 2 && (!buf_b || !r3_exact)) || (r1_ref != NULL && !ref_pad)) {
            free(buf_a); free(buf_b); free(r3_exact); free(ref_pad); free(r2);
            return NMS3_ERR_NOMEM;
        }
        if (ref_pad) {
            for (int t = 0; t < N; t++) ref_pad[NMS3_HIST_PAD + t] = clamp_nlms_x(r1_ref[t]);
        }

        const int32_t *in_st1 = e_in;
        if (cfg->nlms_mode >= 2) {
            NlmsState st2;
            nlms_init(&st2, cfg->nlms2_taps, (ref_pad != NULL ? 6 : -1), cfg->nlms2_mu_q16, ref_pad);
            for (int t = 0; t < N; t++) {
                int32_t p = nlms_predict_padded(&st2, buf_b, t, ref_pad);
                int32_t r3v = add_u32_wrap(e_in[t], p);
                r3_exact[t] = r3v;
                buf_b[NMS3_HIST_PAD + t] = clamp_nlms_x(r3v);
                nlms_update_padded(&st2, buf_b, t, ref_pad, e_in[t]);
            }
            in_st1 = r3_exact;
        }

        NlmsState st1;
        nlms_init(&st1, cfg->nlms1_taps, (ref_pad != NULL ? 4 : -1), cfg->nlms1_mu_q16, ref_pad);
        for (int t = 0; t < N; t++) {
            int32_t p = nlms_predict_padded(&st1, buf_a, t, ref_pad);
            int32_t r2v = add_u32_wrap(in_st1[t], p);
            r2[t] = r2v;
            buf_a[NMS3_HIST_PAD + t] = clamp_nlms_x(r2v);
            nlms_update_padded(&st1, buf_a, t, ref_pad, in_st1[t]);
        }

        free(buf_a);
        free(buf_b);
        free(r3_exact);
        free(ref_pad);
    } else {
        memcpy(r2, e_in, (size_t)N * sizeof(int32_t));
    }

    /* Inverse Stage 2: LTP (SILK subframe gliding pitch or legacy frame LTP) */
    if (!ch_hdr->ltp_en) {
        memcpy(r1_out, r2, (size_t)N * sizeof(int32_t));
    } else if (ch_hdr->ltp_legacy) {
        int lag = (int)ch_hdr->legacy_lag;
        const int16_t *wl = ch_hdr->legacy_w_ltp;
        for (int t = 0; t < N; t++) {
            int32_t p = 0;
            if (t >= lag + 2) {
                int64_t sum = 0;
                for (int kt = 0; kt < NMS3_LTP_TAPS; kt++) {
                    sum += (int64_t)wl[kt] * (int64_t)r1_out[t - lag - 2 + kt];
                }
                p = clamp_pred(asr_i64(sum + 2048LL, 12));
            }
            r1_out[t] = add_u32_wrap(r2[t], p);
        }
    } else {
        int sub_len = cfg->sub_len;
        int n_sub = (N + sub_len - 1) / sub_len;
        for (int sf = 0; sf < n_sub; sf++) {
            int s0 = sf * sub_len;
            int s1 = s0 + sub_len;
            if (s1 > N) s1 = N;
            if (((ch_hdr->voiced_mask >> sf) & 1ULL) == 0ULL) {
                memcpy(r1_out + s0, r2 + s0, (size_t)(s1 - s0) * sizeof(int32_t));
                continue;
            }
            int lag = (int)ch_hdr->sub_lag[sf];
            const int8_t *wl = ch_hdr->sub_w_ltp[sf];
            for (int t = s0; t < s1; t++) {
                int32_t p = 0;
                if (t >= lag + 2) {
                    int64_t sum = (int64_t)wl[0] * (int64_t)r1_out[t - lag - 2]
                                + (int64_t)wl[1] * (int64_t)r1_out[t - lag - 1]
                                + (int64_t)wl[2] * (int64_t)r1_out[t - lag]
                                + (int64_t)wl[3] * (int64_t)r1_out[t - lag + 1]
                                + (int64_t)wl[4] * (int64_t)r1_out[t - lag + 2];
                    p = clamp_pred(asr_i64(sum + 32LL, 6));
                }
                r1_out[t] = add_u32_wrap(r2[t], p);
            }
        }
    }
    free(r2);

    /* Inverse Stage 1: Frame LPC (+ symmetric cross-channel) */
    int qb = ch_hdr->q_bits;
    int64_t half = (qb > 0) ? (1LL << (qb - 1)) : 0LL;
    int n_cross = (x_ref != NULL && cross_r >= 0) ? (2 * cross_r + 1) : 0;
    const int16_t *w = ch_hdr->w_lpc;
    int eff_order = (int)ch_hdr->n_taps - n_cross;
    if (eff_order < 0) eff_order = 0;
    if (eff_order > order) eff_order = order;

    for (int t = 0; t < N; t++) {
        int64_t sum = 0;
        int lim = (t < eff_order) ? t : eff_order;
        for (int i = 0; i < lim; i++) {
            sum += (int64_t)w[i] * (int64_t)x_out[t - 1 - i];
        }
        if (n_cross > 0) {
            const int16_t *wc = w + eff_order;
            for (int kr = -cross_r; kr <= cross_r; kr++) {
                int idx = t + kr;
                if (idx >= 0 && idx < N) {
                    sum += (int64_t)wc[kr + cross_r] * (int64_t)x_ref[idx];
                }
            }
        }
        int32_t p = clamp_pred(asr_i64(sum + half, qb));
        x_out[t] = add_u32_wrap(r1_out[t], p);
    }

    return NMS3_OK;
}

/* ===================== Context-Adaptive rANS Channel Encode / Decode ===================== */
static int rans_encode_channel(
    const int32_t *e,
    const int32_t *e0_ref,
    int N,
    int sub_len,
    uint8_t xvol_w,
    const ChanHdr *ch_hdr,
    uint8_t **out_buf,
    size_t *out_len
) {
    uint8_t *ctxs = (uint8_t *)malloc((size_t)N);
    uint8_t *ks = (uint8_t *)malloc((size_t)N);
    uint8_t *shapes = (uint8_t *)malloc((size_t)N);
    uint32_t *us = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    if (!ctxs || !ks || !shapes || !us) {
        free(ctxs); free(ks); free(shapes); free(us);
        return NMS3_ERR_NOMEM;
    }

    const int use_xvol = (e0_ref != NULL && xvol_w > 0u);
    uint64_t ema_f = 512ULL, ema_s = 512ULL;
    uint64_t ema0_f = 512ULL, ema0_s = 512ULL;
    int n_sub = (N + sub_len - 1) / sub_len;

    for (int sf = 0; sf < n_sub; sf++) {
        int s0 = sf * sub_len;
        int s1 = s0 + sub_len;
        if (s1 > N) s1 = N;

        if (ch_hdr->use_sub_reseed && (((ch_hdr->reseed_mask >> sf) & 1ULL) != 0ULL)) {
            uint64_t rval = reseed_idx_to_q8(ch_hdr->reseed_idx[sf]);
            ema_f = rval;
            ema_s = rval;
        }
        uint8_t sh = ch_hdr->use_sub_shape ? ch_hdr->sub_shape[sf] : ch_hdr->base_shape;

        for (int t = s0; t < s1; t++) {
            uint64_t scale = (ema_f * 3ULL + ema_s * 5ULL) >> 3;
            if (use_xvol) {
                scale = xvol_step_scale(scale, ema_s, e0_ref, t, N, &ema0_f, &ema0_s, xvol_w);
            }
            int ctx = 0, k = 0;
            get_ctx_and_k(scale, &ctx, &k);
            ctxs[t] = (uint8_t)ctx;
            ks[t] = (uint8_t)k;
            shapes[t] = sh;

            uint32_t u = zigzag_enc(e[t]);
            us[t] = u;
            uint64_t u_q8 = ((uint64_t)u) << 8;
            ema_f = (ema_f * 7ULL + u_q8 + 4ULL) >> 3;
            ema_s = (ema_s * 63ULL + u_q8 + 32ULL) >> 6;
        }
    }

    RansEnc enc;
    if (rans_enc_init(&enc, (size_t)N * 4u + 1024u) != NMS3_OK) {
        free(ctxs); free(ks); free(shapes); free(us);
        return NMS3_ERR_NOMEM;
    }

    for (int t = N - 1; t >= 0; t--) {
        uint32_t u = us[t];
        int k = (int)ks[t];
        int ctx = (int)ctxs[t];
        int sh = (int)shapes[t];
        uint32_t q = u >> k;
        uint32_t rem_bits = (k > 0) ? (u & ((1u << k) - 1u)) : 0u;
        const RansModel *m = &g_rans_models[sh][ctx];

        if (k > 0) rans_enc_put_bits_lsb(&enc, rem_bits, k);
        if (q >= (uint32_t)NMS3_Q_ESC) {
            uint32_t esc = q - (uint32_t)NMS3_Q_ESC;
            rans_enc_put_bits_lsb(&enc, esc, 32);
            rans_enc_put(&enc, m->cum[NMS3_Q_ESC], m->freq[NMS3_Q_ESC]);
        } else {
            rans_enc_put(&enc, m->cum[q], m->freq[q]);
        }
    }

    int rc = rans_enc_flush(&enc);
    free(ctxs); free(ks); free(shapes); free(us);
    if (rc != NMS3_OK) {
        free(enc.buf);
        return rc;
    }

    size_t sz = enc.cap - enc.pos;
    uint8_t *out = (uint8_t *)malloc(sz);
    if (!out) {
        free(enc.buf);
        return NMS3_ERR_NOMEM;
    }
    memcpy(out, enc.buf + enc.pos, sz);
    free(enc.buf);
    *out_buf = out;
    *out_len = sz;
    return NMS3_OK;
}

static int rans_decode_channel(
    const uint8_t *buf,
    size_t buf_len,
    const int32_t *e0_ref,
    int N,
    int sub_len,
    uint8_t xvol_w,
    const ChanHdr *ch_hdr,
    int32_t *e_out
) {
    RansDec dec;
    if (rans_dec_init(&dec, buf, buf_len) != NMS3_OK) {
        return NMS3_ERR_TRUNC;
    }

    const int use_xvol = (e0_ref != NULL && xvol_w > 0u);
    uint64_t ema_f = 512ULL, ema_s = 512ULL;
    uint64_t ema0_f = 512ULL, ema0_s = 512ULL;
    int n_sub = (N + sub_len - 1) / sub_len;

    for (int sf = 0; sf < n_sub; sf++) {
        int s0 = sf * sub_len;
        int s1 = s0 + sub_len;
        if (s1 > N) s1 = N;

        if (ch_hdr->use_sub_reseed && (((ch_hdr->reseed_mask >> sf) & 1ULL) != 0ULL)) {
            uint64_t rval = reseed_idx_to_q8(ch_hdr->reseed_idx[sf]);
            ema_f = rval;
            ema_s = rval;
        }
        uint8_t sh = ch_hdr->use_sub_shape ? ch_hdr->sub_shape[sf] : ch_hdr->base_shape;
        const RansModel *models_sh = g_rans_models[sh];

        for (int t = s0; t < s1; t++) {
            uint64_t scale = (ema_f * 3ULL + ema_s * 5ULL) >> 3;
            if (use_xvol) {
                scale = xvol_step_scale(scale, ema_s, e0_ref, t, N, &ema0_f, &ema0_s, xvol_w);
            }
            int ctx = 0, k = 0;
            get_ctx_and_k(scale, &ctx, &k);
            const RansModel *m = &models_sh[ctx];

            uint32_t q = rans_dec_get(&dec, m);
            if (q == (uint32_t)NMS3_Q_ESC) {
                uint32_t esc = rans_dec_get_bits(&dec, 32);
                q = (uint32_t)NMS3_Q_ESC + esc;
            }
            uint32_t rem_bits = (k > 0) ? rans_dec_get_bits(&dec, k) : 0u;
            if (dec.err) return NMS3_ERR_TRUNC;

            uint32_t u = (q << k) | rem_bits;
            e_out[t] = zigzag_dec(u);

            uint64_t u_q8 = ((uint64_t)u) << 8;
            ema_f = (ema_f * 7ULL + u_q8 + 4ULL) >> 3;
            ema_s = (ema_s * 63ULL + u_q8 + 32ULL) >> 6;
        }
    }

    return dec.err ? NMS3_ERR_TRUNC : NMS3_OK;
}

/* ===================== Encoder-Only Analysis (LPC, Subframe LTP, rANS RD) ===================== */
static int solve_cholesky(int n, const double *A_in, const double *b_in, double *x_out, double reg_rel) {
    double *L = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *y = (double *)calloc((size_t)n, sizeof(double));
    if (!L || !y) {
        free(L);
        free(y);
        return -1;
    }
    double trace = 0.0;
    for (int i = 0; i < n; i++) trace += A_in[i * n + i];
    double eps = (trace / (double)n) * reg_rel + 1e-6;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = A_in[i * n + j];
            if (i == j) sum += eps;
            for (int k = 0; k < j; k++) sum -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (sum <= 1e-12) {
                    free(L);
                    free(y);
                    return -1;
                }
                L[i * n + j] = sqrt(sum);
            } else {
                L[i * n + j] = sum / L[j * n + j];
            }
        }
    }
    for (int i = 0; i < n; i++) {
        double sum = b_in[i];
        for (int k = 0; k < i; k++) sum -= L[i * n + k] * y[k];
        y[i] = sum / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double sum = y[i];
        for (int k = i + 1; k < n; k++) sum -= L[k * n + i] * x_out[k];
        x_out[i] = sum / L[i * n + i];
    }
    free(L);
    free(y);
    return 0;
}

static void fit_frame_lpc(
    const int32_t *ch_cur,
    const int32_t *ch_ref,
    int N,
    int order,
    int cross_r,
    int16_t *w_out,
    uint8_t *q_bits_out,
    uint8_t *n_taps_out
) {
    int n_cross = (ch_ref != NULL && cross_r >= 0) ? (2 * cross_r + 1) : 0;
    int eff_order = order;
    if (N < eff_order + 16) {
        eff_order = (N > 16) ? (N - 16) : 0;
    }
    int nt = eff_order + n_cross;
    if (nt > NMS3_MAX_TAPS) {
        eff_order = NMS3_MAX_TAPS - n_cross;
        if (eff_order < 0) eff_order = 0;
        nt = eff_order + n_cross;
    }
    if (nt <= 0) {
        *n_taps_out = 0;
        *q_bits_out = 12;
        return;
    }
    *n_taps_out = (uint8_t)nt;

    int t0 = (eff_order > cross_r) ? eff_order : (cross_r > 0 ? cross_r : 0);
    int t1 = N - ((ch_ref != NULL && cross_r > 0) ? cross_r : 0);
    if (t1 <= t0 + nt) {
        memset(w_out, 0, (size_t)nt * sizeof(int16_t));
        *q_bits_out = 12;
        return;
    }

    double *A = (double *)calloc((size_t)nt * (size_t)nt, sizeof(double));
    double *b = (double *)calloc((size_t)nt, sizeof(double));
    double *x = (double *)calloc((size_t)nt, sizeof(double));
    double row[NMS3_MAX_TAPS];
    if (!A || !b || !x) {
        free(A); free(b); free(x);
        memset(w_out, 0, (size_t)nt * sizeof(int16_t));
        *q_bits_out = 12;
        return;
    }

    /* Exact diagonal covariance reuse when products & partial sums fit exactly in IEEE-754 double (<2^53). */
    double peak = 0.0;
    for (int t = 0; t < N; ++t) {
        double v = fabs((double)ch_cur[t]);
        if (v > peak) peak = v;
        if (n_cross) {
            v = fabs((double)ch_ref[t]);
            if (v > peak) peak = v;
        }
    }
    if (peak * peak * (t1 - t0) < 9007199254740992.0) {
        for (int i = 0; i < nt; ++i) {
            const int ref_i = i >= eff_order;
            const int oi = ref_i ? i - eff_order - cross_r : -1 - i;
            const int32_t *xi = (ref_i ? ch_ref : ch_cur) + (t0 + oi);
            const int len = t1 - t0;
            double rhs = 0.0;
            for (int k = 0; k < len; ++k) rhs += (double)xi[k] * ch_cur[t0 + k];
            b[i] = rhs;
            for (int j = 0; j <= i; ++j) {
                const int ref_j = j >= eff_order;
                const int oj = ref_j ? j - eff_order - cross_r : -1 - j;
                const int32_t *xj = (ref_j ? ch_ref : ch_cur) + (t0 + oj);
                double dot = 0.0;
                if (!ref_i && j > 0) {
                    dot = A[(i - 1) * nt + j - 1] - (double)xi[len] * xj[len];
                    dot += (double)xi[0] * xj[0];
                } else if (i > eff_order && (ref_j ? j > eff_order : j + 1 < eff_order)) {
                    const int prev_j = ref_j ? j - 1 : j + 1;
                    dot = A[(i - 1) * nt + prev_j] - (double)xi[-1] * xj[-1];
                    dot += (double)xi[len - 1] * xj[len - 1];
                } else {
                    for (int k = 0; k < len; ++k) dot += (double)xi[k] * xj[k];
                }
                A[i * nt + j] = dot;
            }
        }
    } else
    for (int t = t0; t < t1; t++) {
        for (int i = 0; i < eff_order; i++) row[i] = (double)ch_cur[t - 1 - i];
        if (n_cross > 0) {
            for (int kr = -cross_r; kr <= cross_r; kr++) {
                row[eff_order + kr + cross_r] = (double)ch_ref[t + kr];
            }
        }
        double yv = (double)ch_cur[t];
        for (int i = 0; i < nt; i++) {
            double ri = row[i];
            b[i] += ri * yv;
            double *Ai = A + (size_t)i * (size_t)nt;
            for (int j = 0; j <= i; j++) {
                Ai[j] += ri * row[j];
            }
        }
    }
    for (int i = 0; i < nt; i++) {
        for (int j = i + 1; j < nt; j++) {
            A[i * nt + j] = A[j * nt + i];
        }
    }

    if (solve_cholesky(nt, A, b, x, 1e-10) != 0) {
        if (solve_cholesky(nt, A, b, x, 1e-6) != 0) {
            memset(x, 0, (size_t)nt * sizeof(double));
        }
    }

    double mx = 0.0;
    for (int i = 0; i < nt; i++) {
        double av = fabs(x[i]);
        if (av > mx) mx = av;
    }
    int qb = 14;
    while (qb > 7 && mx * (double)(1 << qb) > 32760.0) qb--;
    *q_bits_out = (uint8_t)qb;
    double sc = (double)(1 << qb);
    for (int i = 0; i < nt; i++) {
        long long v = llround(x[i] * sc);
        if (v > 32767LL) v = 32767LL;
        if (v < -32767LL) v = -32767LL;
        w_out[i] = (int16_t)v;
    }
    free(A);
    free(b);
    free(x);
}

/* Legacy single frame-level 5-tap LTP (for ablation comparison) */
static void fit_legacy_ltp(const int32_t *r1, int N, int max_lag, ChanHdr *ch_hdr) {
    ch_hdr->ltp_en = 0;
    ch_hdr->ltp_legacy = 0;
    ch_hdr->legacy_lag = 0;
    memset(ch_hdr->legacy_w_ltp, 0, sizeof(ch_hdr->legacy_w_ltp));
    if (N < max_lag + 64) return;

    int best_lags[4] = {64, 64, 64, 64};
    double best_corr[4] = {-1e30, -1e30, -1e30, -1e30};
    double energy0 = 1e-6;
    for (int t = max_lag + 2; t < N; t += 4) {
        double v = (double)r1[t];
        energy0 += v * v;
    }
    for (int lag = 32; lag <= max_lag; lag += 2) {
        double dot = 0.0, e1 = 1e-6;
        for (int t = max_lag + 2; t < N; t += 4) {
            double a = (double)r1[t];
            double bv = (double)r1[t - lag];
            dot += a * bv;
            e1 += bv * bv;
        }
        double score = (dot * dot) / (energy0 * e1);
        if (score > best_corr[3]) {
            int pos = 3;
            while (pos > 0 && score > best_corr[pos - 1]) {
                best_corr[pos] = best_corr[pos - 1];
                best_lags[pos] = best_lags[pos - 1];
                pos--;
            }
            best_corr[pos] = score;
            best_lags[pos] = lag;
        }
    }

    int best_lag = 64;
    double best_score = 0.0;
    for (int c = 0; c < 4; c++) {
        for (int dl = -2; dl <= 2; dl++) {
            int lag = best_lags[c] + dl;
            if (lag < 32 || lag > max_lag) continue;
            double dot = 0.0, e0 = 1e-6, e1 = 1e-6;
            for (int t = lag + 2; t < N; t += 2) {
                double a = (double)r1[t];
                double bv = (double)r1[t - lag];
                dot += a * bv;
                e0 += a * a;
                e1 += bv * bv;
            }
            double score = (dot * dot) / (e0 * e1);
            if (score > best_score) {
                best_score = score;
                best_lag = lag;
            }
        }
    }
    if (best_score < 0.025) return;

    double A[NMS3_LTP_TAPS * NMS3_LTP_TAPS] = {0};
    double bv[NMS3_LTP_TAPS] = {0};
    double xv[NMS3_LTP_TAPS] = {0};
    int t0 = best_lag + 2;
    for (int t = t0; t < N; t++) {
        double row[NMS3_LTP_TAPS];
        for (int kt = 0; kt < NMS3_LTP_TAPS; kt++) row[kt] = (double)r1[t - best_lag - 2 + kt];
        double yv = (double)r1[t];
        for (int i = 0; i < NMS3_LTP_TAPS; i++) {
            bv[i] += row[i] * yv;
            for (int j = 0; j <= i; j++) A[i * NMS3_LTP_TAPS + j] += row[i] * row[j];
        }
    }
    for (int i = 0; i < NMS3_LTP_TAPS; i++) {
        for (int j = i + 1; j < NMS3_LTP_TAPS; j++) A[i * NMS3_LTP_TAPS + j] = A[j * NMS3_LTP_TAPS + i];
    }
    if (solve_cholesky(NMS3_LTP_TAPS, A, bv, xv, 1e-4) != 0) return;

    int16_t wq[NMS3_LTP_TAPS];
    for (int i = 0; i < NMS3_LTP_TAPS; i++) {
        long long v = llround(xv[i] * 4096.0);
        if (v > 32767LL) v = 32767LL;
        if (v < -32767LL) v = -32767LL;
        wq[i] = (int16_t)v;
    }

    int64_t l1_before = 0, l1_after = 0;
    for (int t = t0; t < N; t++) {
        int64_t sum = 0;
        for (int kt = 0; kt < NMS3_LTP_TAPS; kt++) sum += (int64_t)wq[kt] * (int64_t)r1[t - best_lag - 2 + kt];
        int32_t p = clamp_pred(asr_i64(sum + 2048LL, 12));
        int32_t d = sub_u32_wrap(r1[t], p);
        l1_before += llabs((long long)r1[t]);
        l1_after += llabs((long long)d);
    }
    if (l1_after < (int64_t)((double)l1_before * 0.992)) {
        ch_hdr->ltp_en = 1;
        ch_hdr->ltp_legacy = 1;
        ch_hdr->legacy_lag = (uint16_t)best_lag;
        memcpy(ch_hdr->legacy_w_ltp, wq, sizeof(wq));
    }
}

/* SILK-style Subframe Gliding Pitch LTP (~21-23ms subframes, delta-coded contour + voiced gate) */
static void fit_subframe_ltp(const int32_t *r1, int N, int sub_len, int max_lag, ChanHdr *ch_hdr) {
    ch_hdr->ltp_en = 0;
    ch_hdr->ltp_legacy = 0;
    ch_hdr->voiced_mask = 0ULL;
    int n_sub = (N + sub_len - 1) / sub_len;
    if (n_sub > NMS3_MAX_SUB) n_sub = NMS3_MAX_SUB;

    int prev_lag = -1;
    int any_voiced = 0;

    for (int sf = 0; sf < n_sub; sf++) {
        int s0 = sf * sub_len;
        int s1 = s0 + sub_len;
        if (s1 > N) s1 = N;
        int slen = s1 - s0;
        if (slen < 128) continue;

        /* Ensure at least half the subframe has history t >= lag + 2 */
        int avail_max = s0 + slen / 2 - 4;
        if (avail_max > max_lag) avail_max = max_lag;
        if (avail_max < 32) continue;

        /* Compute reference energy on decimated stride-2 grid inside subframe */
        double e0_dec = 1e-6;
        int t_base = s0;
        for (int t = t_base; t < s1; t += 2) {
            double v = (double)r1[t];
            e0_dec += v * v;
        }
        if (e0_dec < 100.0) continue; /* silence / noise floor */

        int top_lags[3] = {64, 64, 64};
        double top_scores[3] = {-1.0, -1.0, -1.0};

        /* 1) If previous subframe was voiced, probe gliding pitch neighborhood first */
        if (prev_lag >= 32) {
            int g_lo = prev_lag - 20;
            int g_hi = prev_lag + 20;
            if (g_lo < 32) g_lo = 32;
            if (g_hi > avail_max) g_hi = avail_max;
            for (int lag = g_lo; lag <= g_hi; lag++) {
                int ts = (s0 > lag + 2) ? s0 : (lag + 2);
                double dot = 0.0, e0 = 1e-6, e1 = 1e-6;
                for (int t = ts; t < s1; t += 2) {
                    double a = (double)r1[t];
                    double bv = (double)r1[t - lag];
                    dot += a * bv;
                    e0 += a * a;
                    e1 += bv * bv;
                }
                double sc = (dot * dot) / (e0 * e1);
                if (sc > top_scores[0]) {
                    top_scores[0] = sc;
                    top_lags[0] = lag;
                }
            }
        }

        /* 2) Coarse global pitch scan (stride-2 lags, stride-4 samples) */
        for (int lag = 32; lag <= avail_max; lag += 2) {
            int ts = (s0 > lag + 2) ? s0 : (lag + 2);
            double dot = 0.0, e0 = 1e-6, e1 = 1e-6;
            for (int t = ts; t < s1; t += 4) {
                double a = (double)r1[t];
                double bv = (double)r1[t - lag];
                dot += a * bv;
                e0 += a * a;
                e1 += bv * bv;
            }
            double sc = (dot * dot) / (e0 * e1);
            if (sc > top_scores[2]) {
                int ins = 2;
                while (ins > 0 && sc > top_scores[ins - 1]) {
                    top_scores[ins] = top_scores[ins - 1];
                    top_lags[ins] = top_lags[ins - 1];
                    ins--;
                }
                top_scores[ins] = sc;
                top_lags[ins] = lag;
            }
        }

        /* 3) Refine +-2 around top-3 candidates */
        int best_lag = 64;
        double best_sc = 0.0;
        for (int ci = 0; ci < 3; ci++) {
            if (top_scores[ci] < 0.02) continue;
            for (int dl = -2; dl <= 2; dl++) {
                int lag = top_lags[ci] + dl;
                if (lag < 32 || lag > avail_max) continue;
                int ts = (s0 > lag + 2) ? s0 : (lag + 2);
                double dot = 0.0, e0 = 1e-6, e1 = 1e-6;
                for (int t = ts; t < s1; t += 2) {
                    double a = (double)r1[t];
                    double bv = (double)r1[t - lag];
                    dot += a * bv;
                    e0 += a * a;
                    e1 += bv * bv;
                }
                double sc = (dot * dot) / (e0 * e1);
                if (sc > best_sc) {
                    best_sc = sc;
                    best_lag = lag;
                }
            }
        }

        /* Voiced/unvoiced periodicity gate: skip unvoiced/noise subframes cleanly! */
        if (best_sc < 0.045) continue;

        /* Fit 5-tap LTP weights on [ts .. s1) */
        int ts = (s0 > best_lag + 2) ? s0 : (best_lag + 2);
        int n_eff = s1 - ts;
        if (n_eff < 64) continue;

        double A[NMS3_LTP_TAPS * NMS3_LTP_TAPS] = {0};
        double bv[NMS3_LTP_TAPS] = {0};
        double xv[NMS3_LTP_TAPS] = {0};
        for (int t = ts; t < s1; t++) {
            double row[NMS3_LTP_TAPS];
            for (int kt = 0; kt < NMS3_LTP_TAPS; kt++) row[kt] = (double)r1[t - best_lag - 2 + kt];
            double yv = (double)r1[t];
            for (int i = 0; i < NMS3_LTP_TAPS; i++) {
                bv[i] += row[i] * yv;
                for (int j = 0; j <= i; j++) A[i * NMS3_LTP_TAPS + j] += row[i] * row[j];
            }
        }
        for (int i = 0; i < NMS3_LTP_TAPS; i++) {
            for (int j = i + 1; j < NMS3_LTP_TAPS; j++) A[i * NMS3_LTP_TAPS + j] = A[j * NMS3_LTP_TAPS + i];
        }
        if (solve_cholesky(NMS3_LTP_TAPS, A, bv, xv, 5e-4) != 0) continue;

        int8_t wq[NMS3_LTP_TAPS];
        for (int i = 0; i < NMS3_LTP_TAPS; i++) {
            long long v = llround(xv[i] * 64.0);
            if (v > 127LL) v = 127LL;
            if (v < -127LL) v = -127LL;
            wq[i] = (int8_t)v;
        }

        /* Exact integer L1 RD gate against real header cost (lag delta + 5 weights) */
        int64_t l1_before = 0, l1_after = 0;
        for (int t = ts; t < s1; t++) {
            int64_t sum = (int64_t)wq[0] * (int64_t)r1[t - best_lag - 2]
                        + (int64_t)wq[1] * (int64_t)r1[t - best_lag - 1]
                        + (int64_t)wq[2] * (int64_t)r1[t - best_lag]
                        + (int64_t)wq[3] * (int64_t)r1[t - best_lag + 1]
                        + (int64_t)wq[4] * (int64_t)r1[t - best_lag + 2];
            int32_t p = clamp_pred(asr_i64(sum + 32LL, 6));
            int32_t d = sub_u32_wrap(r1[t], p);
            l1_before += llabs((long long)r1[t]);
            l1_after += llabs((long long)d);
        }

        if (l1_after <= 0 || l1_after >= l1_before) continue;
        int lag_bytes = 2;
        if (prev_lag >= 32) {
            int dlag = best_lag - prev_lag;
            lag_bytes = (dlag >= -127 && dlag <= 127) ? 1 : 3;
        }
        double hdr_bits = (double)(lag_bytes + NMS3_LTP_TAPS) * 8.0;
        double est_saved_bits = (double)n_eff * log2((double)l1_before / (double)l1_after);
        /* Require clear net win over header bytes + 28 bits margin (accounting for downstream NLMS) */
        if (est_saved_bits > hdr_bits + 28.0) {
            ch_hdr->voiced_mask |= (1ULL << sf);
            ch_hdr->sub_lag[sf] = (uint16_t)best_lag;
            memcpy(ch_hdr->sub_w_ltp[sf], wq, NMS3_LTP_TAPS);
            prev_lag = best_lag;
            any_voiced = 1;
        }
    }

    if (any_voiced) {
        ch_hdr->ltp_en = 1;
        ch_hdr->ltp_legacy = 0;
    }
}

/* Estimate exact Shannon bits for one channel under given rANS settings (encoder RD selection) */
static double estimate_channel_rans_bits(
    const int32_t *e,
    const int32_t *e0_ref,
    int N,
    int sub_len,
    uint8_t xvol_w,
    const ChanHdr *ch_hdr,
    double *out_sub_bits
) {
    const int use_xvol = (e0_ref != NULL && xvol_w > 0u);
    uint64_t ema_f = 512ULL, ema_s = 512ULL;
    uint64_t ema0_f = 512ULL, ema0_s = 512ULL;
    double total_bits = 0.0;
    int n_sub = (N + sub_len - 1) / sub_len;

    for (int sf = 0; sf < n_sub; sf++) {
        int s0 = sf * sub_len;
        int s1 = s0 + sub_len;
        if (s1 > N) s1 = N;

        if (ch_hdr->use_sub_reseed && (((ch_hdr->reseed_mask >> sf) & 1ULL) != 0ULL)) {
            uint64_t rval = reseed_idx_to_q8(ch_hdr->reseed_idx[sf]);
            ema_f = rval;
            ema_s = rval;
        }
        uint8_t sh = ch_hdr->use_sub_shape ? ch_hdr->sub_shape[sf] : ch_hdr->base_shape;
        const RansModel *models_sh = g_rans_models[sh];
        double sf_bits = 0.0;

        for (int t = s0; t < s1; t++) {
            uint64_t scale = (ema_f * 3ULL + ema_s * 5ULL) >> 3;
            if (use_xvol) {
                scale = xvol_step_scale(scale, ema_s, e0_ref, t, N, &ema0_f, &ema0_s, xvol_w);
            }
            int ctx = 0, k = 0;
            get_ctx_and_k(scale, &ctx, &k);
            uint32_t u = zigzag_enc(e[t]);
            uint32_t q = u >> k;
            const RansModel *m = &models_sh[ctx];
            if (q < (uint32_t)NMS3_Q_ESC) {
                sf_bits += 12.0 - log2((double)m->freq[q]) + (double)k;
            } else {
                sf_bits += 12.0 - log2((double)m->freq[NMS3_Q_ESC]) + (double)k + 32.0;
            }
            uint64_t u_q8 = ((uint64_t)u) << 8;
            ema_f = (ema_f * 7ULL + u_q8 + 4ULL) >> 3;
            ema_s = (ema_s * 63ULL + u_q8 + 32ULL) >> 6;
        }
        if (out_sub_bits) out_sub_bits[sf] = sf_bits;
        total_bits += sf_bits;
    }
    return total_bits;
}

/* Optimize rANS base_shape, optional per-subframe shape, and optional per-subframe energy reseed */
static double optimize_channel_rans_hdr(
    const int32_t *e,
    const int32_t *e0_ref,
    int N,
    int sub_len,
    uint8_t xvol_w,
    uint32_t enc_flags,
    ChanHdr *ch_hdr
) {
    int n_sub = (N + sub_len - 1) / sub_len;
    if (n_sub > NMS3_MAX_SUB) n_sub = NMS3_MAX_SUB;

    ch_hdr->use_sub_shape = 0;
    ch_hdr->use_sub_reseed = 0;
    ch_hdr->reseed_mask = 0ULL;

    /* 1) Evaluate all 4 shapes across every subframe in 4 fast passes */
    double sub_bits[NMS3_N_SHAPES][NMS3_MAX_SUB];
    double best_frame_bits = 1e30;
    uint8_t best_base = 0;
    for (int sh = 0; sh < NMS3_N_SHAPES; sh++) {
        ch_hdr->base_shape = (uint8_t)sh;
        double tb = estimate_channel_rans_bits(e, e0_ref, N, sub_len, xvol_w, ch_hdr, sub_bits[sh]);
        if (tb < best_frame_bits) {
            best_frame_bits = tb;
            best_base = (uint8_t)sh;
        }
    }
    ch_hdr->base_shape = best_base;
    double cur_total = best_frame_bits;

    /* 2) Per-subframe tail shape selection (strictly RD-gated vs (n_sub+3)/4 header bytes!) */
    if ((enc_flags & NMS3_ENC_NO_SUB_SHAPE) == 0u && n_sub > 1) {
        double sum_best = 0.0;
        uint8_t best_sh[NMS3_MAX_SUB];
        for (int sf = 0; sf < n_sub; sf++) {
            double sb = sub_bits[0][sf];
            uint8_t bs = 0;
            for (int sh = 1; sh < NMS3_N_SHAPES; sh++) {
                if (sub_bits[sh][sf] < sb) {
                    sb = sub_bits[sh][sf];
                    bs = (uint8_t)sh;
                }
            }
            best_sh[sf] = bs;
            sum_best += sb;
        }
        double sub_hdr_bits = (double)((n_sub + 3) / 4) * 8.0;
        if (sum_best + sub_hdr_bits + 8.0 < cur_total) {
            ch_hdr->use_sub_shape = 1;
            memcpy(ch_hdr->sub_shape, best_sh, (size_t)n_sub);
            cur_total = sum_best + sub_hdr_bits;
        }
    }

    /* 3) Per-subframe energy-class reseed (handles silence<->vocal / transient jumps!) */
    if ((enc_flags & NMS3_ENC_NO_SUB_RESEED) == 0u && n_sub > 1) {
        /* Measure continuous EMA vs optimal reseed at each subframe start */
        const int use_xvol = (e0_ref != NULL && xvol_w > 0u);
        uint64_t ema_f = 512ULL, ema_s = 512ULL, ema0_f = 512ULL, ema0_s = 512ULL;
        uint64_t cand_mask = 0ULL;
        uint8_t cand_idx[NMS3_MAX_SUB];
        memset(cand_idx, 0, sizeof(cand_idx));
        double total_gain = 0.0;

        for (int sf = 0; sf < n_sub; sf++) {
            int s0 = sf * sub_len;
            int s1 = s0 + sub_len;
            if (s1 > N) s1 = N;
            int slen = s1 - s0;
            uint8_t sh = ch_hdr->use_sub_shape ? ch_hdr->sub_shape[sf] : ch_hdr->base_shape;
            const RansModel *models_sh = g_rans_models[sh];

            /* Compute mean zigzag magnitude of the first 64 samples of this subframe */
            int probe = (slen < 64) ? slen : 64;
            uint64_t u_sum = 0ULL;
            for (int t = s0; t < s0 + probe; t++) {
                u_sum += (uint64_t)zigzag_enc(e[t]);
            }
            uint64_t mean_q8 = (u_sum * 256ULL) / (uint64_t)probe;
            if (mean_q8 < 64ULL) mean_q8 = 64ULL;

            /* Only test reseed if starting EMA differs by >= 2.5x from subframe start */
            uint64_t cur_scale = (ema_f * 3ULL + ema_s * 5ULL) >> 3;
            int do_test = (mean_q8 * 2ULL > cur_scale * 5ULL) || (cur_scale * 2ULL > mean_q8 * 5ULL);

            double cont_bits = 0.0;
            uint64_t c_ef = ema_f, c_es = ema_s, c_e0f = ema0_f, c_e0s = ema0_s;
            int win = (slen < 192) ? slen : 192;
            for (int t = s0; t < s0 + win; t++) {
                uint64_t sc = (c_ef * 3ULL + c_es * 5ULL) >> 3;
                if (use_xvol) {
                    sc = xvol_step_scale(sc, c_es, e0_ref, t, N, &c_e0f, &c_e0s, xvol_w);
                }
                int ctx = 0, k = 0;
                get_ctx_and_k(sc, &ctx, &k);
                uint32_t u = zigzag_enc(e[t]);
                uint32_t q = u >> k;
                const RansModel *m = &models_sh[ctx];
                cont_bits += 12.0 - log2((double)m->freq[q < (uint32_t)NMS3_Q_ESC ? q : (uint32_t)NMS3_Q_ESC])
                           + (double)k + (q >= (uint32_t)NMS3_Q_ESC ? 32.0 : 0.0);
                uint64_t uq = ((uint64_t)u) << 8;
                c_ef = (c_ef * 7ULL + uq + 4ULL) >> 3;
                c_es = (c_es * 63ULL + uq + 32ULL) >> 6;
            }

            if (do_test) {
                /* Pick closest 0.5-bit reseed index */
                int b_log = ilog2_u64(mean_q8);
                int idx_est = (b_log - 6) * 2;
                if (idx_est < 0) idx_est = 0;
                if (idx_est > 61) idx_est = 61;
                uint8_t best_ridx = (uint8_t)idx_est;
                double best_rbits = cont_bits;
                for (int rtry = idx_est; rtry <= idx_est + 2 && rtry < 64; rtry++) {
                    uint64_t rv = reseed_idx_to_q8((uint8_t)rtry);
                    uint64_t r_ef = rv, r_es = rv, r_e0f = ema0_f, r_e0s = ema0_s;
                    double rb = 0.0;
                    for (int t = s0; t < s0 + win; t++) {
                        uint64_t sc = (r_ef * 3ULL + r_es * 5ULL) >> 3;
                        if (use_xvol) {
                            sc = xvol_step_scale(sc, r_es, e0_ref, t, N, &r_e0f, &r_e0s, xvol_w);
                        }
                        int ctx = 0, k = 0;
                        get_ctx_and_k(sc, &ctx, &k);
                        uint32_t u = zigzag_enc(e[t]);
                        uint32_t q = u >> k;
                        const RansModel *m = &models_sh[ctx];
                        rb += 12.0 - log2((double)m->freq[q < (uint32_t)NMS3_Q_ESC ? q : (uint32_t)NMS3_Q_ESC])
                            + (double)k + (q >= (uint32_t)NMS3_Q_ESC ? 32.0 : 0.0);
                        uint64_t uq = ((uint64_t)u) << 8;
                        r_ef = (r_ef * 7ULL + uq + 4ULL) >> 3;
                        r_es = (r_es * 63ULL + uq + 32ULL) >> 6;
                    }
                    if (rb < best_rbits) {
                        best_rbits = rb;
                        best_ridx = (uint8_t)rtry;
                    }
                }
                /* Each reseeded subframe costs 1 byte = 8 bits; require >= 12 bits win */
                if (best_rbits + 12.0 < cont_bits) {
                    cand_mask |= (1ULL << sf);
                    cand_idx[sf] = best_ridx;
                    total_gain += (cont_bits - best_rbits - 8.0);
                    uint64_t rv = reseed_idx_to_q8(best_ridx);
                    ema_f = rv;
                    ema_s = rv;
                }
            }

            /* Advance EMA to end of subframe */
            for (int t = s0; t < s1; t++) {
                if (use_xvol) {
                    (void)xvol_step_scale(512ULL, ema_s, e0_ref, t, N, &ema0_f, &ema0_s, xvol_w);
                }
                uint64_t uq = ((uint64_t)zigzag_enc(e[t])) << 8;
                ema_f = (ema_f * 7ULL + uq + 4ULL) >> 3;
                ema_s = (ema_s * 63ULL + uq + 32ULL) >> 6;
            }
        }

        double mask_bits = (double)((n_sub + 7) / 8) * 8.0;
        if (cand_mask != 0ULL && total_gain > mask_bits + 8.0) {
            ch_hdr->use_sub_reseed = 1;
            ch_hdr->reseed_mask = cand_mask;
            memcpy(ch_hdr->reseed_idx, cand_idx, (size_t)n_sub);
            cur_total -= (total_gain - mask_bits);
        }
    }

    return cur_total;
}

/* ===================== Frame Header Serialization / Deserialization ===================== */
static int serialize_frame_hdr(ByteVec *out, const FrameHdr *h, uint8_t ch, int n_sub) {
    int has_wasted = 0;
    for (uint8_t c = 0; c < ch; c++) {
        if (h->wasted_lsb[c] != 0u) has_wasted = 1;
    }
    int has_zero = (h->zero_mask != 0u) ? 1 : 0;

    uint8_t fflags = (uint8_t)((h->stereo_ms & 1u)
                             | ((h->pre_diff & 3u) << 1)
                             | ((h->xvol_alpha & 3u) << 3)
                             | ((has_wasted & 1) << 6)
                             | ((has_zero & 1) << 7));
    if (bv_push_u8(out, fflags) != NMS3_OK) return NMS3_ERR_NOMEM;

    if (has_wasted) {
        if (ch == 1u) {
            if (bv_push_u8(out, h->wasted_lsb[0]) != NMS3_OK) return NMS3_ERR_NOMEM;
        } else if (ch == 2u) {
            uint8_t wb = (uint8_t)((h->wasted_lsb[0] & 0x0Fu) | ((h->wasted_lsb[1] & 0x0Fu) << 4));
            if (bv_push_u8(out, wb) != NMS3_OK) return NMS3_ERR_NOMEM;
        } else {
            if (bv_push(out, h->wasted_lsb, ch) != NMS3_OK) return NMS3_ERR_NOMEM;
        }
    }
    if (has_zero) {
        if (bv_push_u8(out, h->zero_mask) != NMS3_OK) return NMS3_ERR_NOMEM;
    }

    int mask_bytes = (n_sub + 7) / 8;
    int shape_bytes = (n_sub + 3) / 4;

    for (uint8_t c = 0; c < ch; c++) {
        if ((h->zero_mask >> c) & 1u) continue;
        const ChanHdr *ch_h = &h->ch[c];
        uint8_t cflags = (uint8_t)((ch_h->base_shape & 3u)
                                 | ((ch_h->ltp_en & 1u) << 2)
                                 | ((ch_h->ltp_legacy & 1u) << 3)
                                 | ((ch_h->use_sub_shape & 1u) << 4)
                                 | ((ch_h->use_sub_reseed & 1u) << 5));
        if (bv_push_u8(out, cflags) != NMS3_OK) return NMS3_ERR_NOMEM;
        if (bv_push_u8(out, ch_h->q_bits) != NMS3_OK) return NMS3_ERR_NOMEM;
        if (bv_push_u8(out, ch_h->n_taps) != NMS3_OK) return NMS3_ERR_NOMEM;
        for (int ti = 0; ti < (int)ch_h->n_taps; ti++) {
            if (bv_push_le16(out, (uint16_t)ch_h->w_lpc[ti]) != NMS3_OK) return NMS3_ERR_NOMEM;
        }

        if (ch_h->ltp_en) {
            if (ch_h->ltp_legacy) {
                if (bv_push_le16(out, ch_h->legacy_lag) != NMS3_OK) return NMS3_ERR_NOMEM;
                for (int kt = 0; kt < NMS3_LTP_TAPS; kt++) {
                    if (bv_push_le16(out, (uint16_t)ch_h->legacy_w_ltp[kt]) != NMS3_OK) return NMS3_ERR_NOMEM;
                }
            } else {
                for (int mb = 0; mb < mask_bytes; mb++) {
                    if (bv_push_u8(out, (uint8_t)((ch_h->voiced_mask >> (mb * 8)) & 0xFFULL)) != NMS3_OK) {
                        return NMS3_ERR_NOMEM;
                    }
                }
                int prev_lag = -1;
                for (int sf = 0; sf < n_sub; sf++) {
                    if (((ch_h->voiced_mask >> sf) & 1ULL) == 0ULL) continue;
                    int lag = (int)ch_h->sub_lag[sf];
                    if (prev_lag < 0) {
                        if (bv_push_le16(out, (uint16_t)lag) != NMS3_OK) return NMS3_ERR_NOMEM;
                    } else {
                        int dlag = lag - prev_lag;
                        if (dlag >= -127 && dlag <= 127) {
                            if (bv_push_u8(out, (uint8_t)(int8_t)dlag) != NMS3_OK) return NMS3_ERR_NOMEM;
                        } else {
                            if (bv_push_u8(out, (uint8_t)(int8_t)(-128)) != NMS3_OK) return NMS3_ERR_NOMEM;
                            if (bv_push_le16(out, (uint16_t)lag) != NMS3_OK) return NMS3_ERR_NOMEM;
                        }
                    }
                    prev_lag = lag;
                    if (bv_push(out, ch_h->sub_w_ltp[sf], NMS3_LTP_TAPS) != NMS3_OK) return NMS3_ERR_NOMEM;
                }
            }
        }

        if (ch_h->use_sub_shape) {
            uint8_t packed[NMS3_MAX_SUB / 4 + 1];
            memset(packed, 0, sizeof(packed));
            for (int sf = 0; sf < n_sub; sf++) {
                packed[sf >> 2] |= (uint8_t)((ch_h->sub_shape[sf] & 3u) << ((sf & 3) * 2));
            }
            if (bv_push(out, packed, (size_t)shape_bytes) != NMS3_OK) return NMS3_ERR_NOMEM;
        }

        if (ch_h->use_sub_reseed) {
            for (int mb = 0; mb < mask_bytes; mb++) {
                if (bv_push_u8(out, (uint8_t)((ch_h->reseed_mask >> (mb * 8)) & 0xFFULL)) != NMS3_OK) {
                    return NMS3_ERR_NOMEM;
                }
            }
            for (int sf = 0; sf < n_sub; sf++) {
                if (((ch_h->reseed_mask >> sf) & 1ULL) == 0ULL) continue;
                if (bv_push_u8(out, ch_h->reseed_idx[sf]) != NMS3_OK) return NMS3_ERR_NOMEM;
            }
        }
    }
    return NMS3_OK;
}

static int deserialize_frame_hdr(
    const uint8_t *in,
    size_t len,
    size_t *pos_io,
    uint8_t ch,
    int n_sub,
    FrameHdr *h
) {
    size_t p = *pos_io;
    memset(h, 0, sizeof(*h));
    if (p + 1u > len) return NMS3_ERR_TRUNC;
    uint8_t fflags = in[p++];
    h->stereo_ms = fflags & 1u;
    h->pre_diff = (fflags >> 1) & 3u;
    h->xvol_alpha = (fflags >> 3) & 3u;
    int has_wasted = (fflags >> 6) & 1u;
    int has_zero = (fflags >> 7) & 1u;
    if (h->pre_diff > 2u) return NMS3_ERR_FORMAT;

    if (has_wasted) {
        if (ch == 1u) {
            if (p + 1u > len) return NMS3_ERR_TRUNC;
            h->wasted_lsb[0] = in[p++];
            if (h->wasted_lsb[0] > 23u) return NMS3_ERR_FORMAT;
        } else if (ch == 2u) {
            if (p + 1u > len) return NMS3_ERR_TRUNC;
            uint8_t wb = in[p++];
            h->wasted_lsb[0] = wb & 0x0Fu;
            h->wasted_lsb[1] = (wb >> 4) & 0x0Fu;
        } else {
            if (p + ch > len) return NMS3_ERR_TRUNC;
            for (uint8_t c = 0; c < ch; c++) {
                h->wasted_lsb[c] = in[p++];
                if (h->wasted_lsb[c] > 23u) return NMS3_ERR_FORMAT;
            }
        }
    }
    if (has_zero) {
        if (p + 1u > len) return NMS3_ERR_TRUNC;
        h->zero_mask = in[p++];
    }

    int mask_bytes = (n_sub + 7) / 8;
    int shape_bytes = (n_sub + 3) / 4;

    for (uint8_t c = 0; c < ch; c++) {
        if ((h->zero_mask >> c) & 1u) continue;
        ChanHdr *ch_h = &h->ch[c];
        if (p + 3u > len) return NMS3_ERR_TRUNC;
        uint8_t cflags = in[p++];
        ch_h->base_shape = cflags & 3u;
        ch_h->ltp_en = (cflags >> 2) & 1u;
        ch_h->ltp_legacy = (cflags >> 3) & 1u;
        ch_h->use_sub_shape = (cflags >> 4) & 1u;
        ch_h->use_sub_reseed = (cflags >> 5) & 1u;
        if ((cflags & 0xC0u) != 0u) return NMS3_ERR_FORMAT;

        ch_h->q_bits = in[p++];
        ch_h->n_taps = in[p++];
        if (ch_h->q_bits > 15u || ch_h->n_taps > NMS3_MAX_TAPS) return NMS3_ERR_FORMAT;
        if (p + (size_t)ch_h->n_taps * 2u > len) return NMS3_ERR_TRUNC;
        for (int ti = 0; ti < (int)ch_h->n_taps; ti++) {
            ch_h->w_lpc[ti] = (int16_t)rd_le16(in + p);
            p += 2u;
        }

        if (ch_h->ltp_en) {
            if (ch_h->ltp_legacy) {
                if (p + 2u + NMS3_LTP_TAPS * 2u > len) return NMS3_ERR_TRUNC;
                ch_h->legacy_lag = rd_le16(in + p);
                p += 2u;
                if (ch_h->legacy_lag < 4u || ch_h->legacy_lag > 8192u) return NMS3_ERR_FORMAT;
                for (int kt = 0; kt < NMS3_LTP_TAPS; kt++) {
                    ch_h->legacy_w_ltp[kt] = (int16_t)rd_le16(in + p);
                    p += 2u;
                }
            } else {
                if (p + (size_t)mask_bytes > len) return NMS3_ERR_TRUNC;
                uint64_t vm = 0ULL;
                for (int mb = 0; mb < mask_bytes; mb++) {
                    vm |= ((uint64_t)in[p++]) << (mb * 8);
                }
                ch_h->voiced_mask = vm;
                int prev_lag = -1;
                for (int sf = 0; sf < n_sub; sf++) {
                    if (((vm >> sf) & 1ULL) == 0ULL) continue;
                    int lag = 0;
                    if (prev_lag < 0) {
                        if (p + 2u > len) return NMS3_ERR_TRUNC;
                        lag = (int)rd_le16(in + p);
                        p += 2u;
                    } else {
                        if (p + 1u > len) return NMS3_ERR_TRUNC;
                        int8_t dlag = (int8_t)in[p++];
                        if (dlag == -128) {
                            if (p + 2u > len) return NMS3_ERR_TRUNC;
                            lag = (int)rd_le16(in + p);
                            p += 2u;
                        } else {
                            lag = prev_lag + (int)dlag;
                        }
                    }
                    if (lag < 4 || lag > 8192) return NMS3_ERR_FORMAT;
                    if (p + NMS3_LTP_TAPS > len) return NMS3_ERR_TRUNC;
                    ch_h->sub_lag[sf] = (uint16_t)lag;
                    memcpy(ch_h->sub_w_ltp[sf], in + p, NMS3_LTP_TAPS);
                    p += NMS3_LTP_TAPS;
                    prev_lag = lag;
                }
            }
        }

        if (ch_h->use_sub_shape) {
            if (p + (size_t)shape_bytes > len) return NMS3_ERR_TRUNC;
            for (int sf = 0; sf < n_sub; sf++) {
                ch_h->sub_shape[sf] = (uint8_t)((in[p + (size_t)(sf >> 2)] >> ((sf & 3) * 2)) & 3u);
            }
            p += (size_t)shape_bytes;
        }

        if (ch_h->use_sub_reseed) {
            if (p + (size_t)mask_bytes > len) return NMS3_ERR_TRUNC;
            uint64_t rm = 0ULL;
            for (int mb = 0; mb < mask_bytes; mb++) {
                rm |= ((uint64_t)in[p++]) << (mb * 8);
            }
            ch_h->reseed_mask = rm;
            for (int sf = 0; sf < n_sub; sf++) {
                if (((rm >> sf) & 1ULL) == 0ULL) continue;
                if (p + 1u > len) return NMS3_ERR_TRUNC;
                uint8_t ridx = in[p++];
                if (ridx >= 64u) return NMS3_ERR_FORMAT;
                ch_h->reseed_idx[sf] = ridx;
            }
        }
    }

    *pos_io = p;
    return NMS3_OK;
}

/* ===================== Public API: nms3_encode_pcm_ex / nms3_encode_pcm ===================== */
int nms3_encode_pcm_ex(
    const int32_t *pcm,
    uint32_t n_frames,
    uint32_t sr,
    uint8_t ch,
    uint8_t bits,
    uint32_t frame_size,
    uint32_t enc_flags,
    uint8_t **out_buf,
    size_t *out_len
) {
    if (!out_buf || !out_len || ch < 1u || ch > NMS3_MAX_CH || sr == 0u) {
        return NMS3_ERR_ARG;
    }
    if (bits != 8u && bits != 16u && bits != 24u) {
        return NMS3_ERR_ARG;
    }
    if (n_frames > 0u && !pcm) {
        return NMS3_ERR_ARG;
    }

    ensure_rans_models();

    uint32_t F = (frame_size > 0u) ? frame_size : 32768u;
    if (F < 256u) F = 256u;
    if (F > 65536u) F = 65536u;

    uint8_t sub_log2 = (sr > 60000u) ? 11u : 10u; /* 2048 at 96k (~21ms), 1024 at <=48k (~21-23ms) */
    int sub_len = 1 << sub_log2;
    while (((int)F + sub_len - 1) / sub_len > NMS3_MAX_SUB) {
        sub_log2++;
        sub_len = 1 << sub_log2;
    }

    CoreCfg cfg;
    cfg.lpc_order = 48;
    cfg.cross_radius = (ch == 2u) ? 12 : 0;
    cfg.sub_len = sub_len;
    cfg.nlms_mode = 2;
    cfg.nlms1_taps = 16;
    cfg.nlms1_mu_q16 = 2400;
    cfg.nlms2_taps = 48;
    cfg.nlms2_mu_q16 = 768;

    int max_lag = (sr > 60000u) ? 2048 : 1024;
    uint8_t eff_pd = (sr > 50000u) ? 2u : 0u;

    ByteVec stream;
    if (bv_init(&stream, (size_t)n_frames * (size_t)ch * 2u + 1024u) != NMS3_OK) {
        return NMS3_ERR_NOMEM;
    }

    uint8_t ghdr[NMS3_GHDR_SIZE];
    wr_le32(ghdr + 0, NMS3_MAGIC_U32);
    wr_le32(ghdr + 4, n_frames);
    wr_le32(ghdr + 8, sr);
    ghdr[12] = ch;
    ghdr[13] = bits;
    ghdr[14] = 1u; /* bitstream version 1 */
    ghdr[15] = 0u; /* reserved flags */
    wr_le32(ghdr + 16, F);
    ghdr[20] = (uint8_t)cfg.lpc_order;
    ghdr[21] = (uint8_t)cfg.cross_radius;
    ghdr[22] = sub_log2;
    ghdr[23] = (uint8_t)cfg.nlms_mode;
    if (bv_push(&stream, ghdr, NMS3_GHDR_SIZE) != NMS3_OK) {
        free(stream.data);
        return NMS3_ERR_NOMEM;
    }

    if (n_frames == 0u) {
        *out_buf = stream.data;
        *out_len = stream.size;
        return NMS3_OK;
    }

    int32_t *raw_ch[NMS3_MAX_CH];
    int32_t *work_ch[NMS3_MAX_CH];
    int32_t *r1_ch[NMS3_MAX_CH];
    int32_t *r2_tmp = (int32_t *)malloc((size_t)F * sizeof(int32_t));
    int32_t *e_ch[NMS3_MAX_CH];
    int32_t *best_e[NMS3_MAX_CH];
    int alloc_ok = (r2_tmp != NULL);
    for (uint8_t c = 0; c < ch; c++) {
        raw_ch[c] = (int32_t *)malloc((size_t)F * sizeof(int32_t));
        work_ch[c] = (int32_t *)malloc((size_t)F * sizeof(int32_t));
        r1_ch[c] = (int32_t *)malloc((size_t)F * sizeof(int32_t));
        e_ch[c] = (int32_t *)malloc((size_t)F * sizeof(int32_t));
        best_e[c] = (int32_t *)malloc((size_t)F * sizeof(int32_t));
        if (!raw_ch[c] || !work_ch[c] || !r1_ch[c] || !e_ch[c] || !best_e[c]) alloc_ok = 0;
    }
    if (!alloc_ok) {
        free(r2_tmp);
        for (uint8_t c = 0; c < ch; c++) {
            free(raw_ch[c]); free(work_ch[c]); free(r1_ch[c]); free(e_ch[c]); free(best_e[c]);
        }
        free(stream.data);
        return NMS3_ERR_NOMEM;
    }

    int rc = NMS3_OK;
    uint32_t n_blk = (n_frames + F - 1u) / F;

    for (uint32_t fi = 0; fi < n_blk && rc == NMS3_OK; fi++) {
        uint32_t i0 = fi * F;
        int Lf = (int)((n_frames - i0 > F) ? F : (n_frames - i0));
        int n_sub = (Lf + sub_len - 1) / sub_len;

        /* De-interleave & detect per-channel wasted LSBs */
        uint8_t wasted[NMS3_MAX_CH];
        memset(wasted, 0, sizeof(wasted));
        for (uint8_t c = 0; c < ch; c++) {
            uint32_t or_mask = 0u;
            for (int t = 0; t < Lf; t++) {
                int32_t v = pcm[(size_t)(i0 + (uint32_t)t) * ch + c];
                raw_ch[c][t] = v;
                or_mask |= (uint32_t)v;
            }
            if ((enc_flags & NMS3_ENC_NO_WASTED_LSB) == 0u && or_mask != 0u) {
                int tz = ctz_u32(or_mask);
                int max_w = (ch == 2u) ? 15 : 23;
                if (tz > max_w) tz = max_w;
                if (tz > 0) {
                    wasted[c] = (uint8_t)tz;
                    for (int t = 0; t < Lf; t++) {
                        raw_ch[c][t] = (int32_t)asr_i64((int64_t)raw_ch[c][t], tz);
                    }
                }
            }
        }

        /* Try L/R vs M/S for stereo (mono tries mode 0 only) */
        int try_end = (ch == 2u) ? 1 : 0;
        FrameHdr best_hdr;
        memset(&best_hdr, 0, sizeof(best_hdr));
        double best_bits = 1e30;

        for (int use_ms = 0; use_ms <= try_end; use_ms++) {
            FrameHdr h;
            memset(&h, 0, sizeof(h));
            h.stereo_ms = (uint8_t)use_ms;
            h.pre_diff = (Lf > 64) ? eff_pd : 0u;
            memcpy(h.wasted_lsb, wasted, sizeof(wasted));

            if (ch == 2u && use_ms) {
                for (int t = 0; t < Lf; t++) {
                    int32_t lv = raw_ch[0][t];
                    int32_t rv = raw_ch[1][t];
                    int32_t sv = sub_u32_wrap(lv, rv);
                    int32_t mv = add_u32_wrap(rv, asr1_i32(sv));
                    work_ch[0][t] = mv;
                    work_ch[1][t] = sv;
                }
            } else {
                for (uint8_t c = 0; c < ch; c++) {
                    memcpy(work_ch[c], raw_ch[c], (size_t)Lf * sizeof(int32_t));
                }
            }

            /* Detect all-zero channels (handles silence & dual-mono M/S side channel in 0 bytes!) */
            for (uint8_t c = 0; c < ch; c++) {
                int nonzero = 0;
                for (int t = 0; t < Lf; t++) {
                    if (work_ch[c][t] != 0) { nonzero = 1; break; }
                }
                if (!nonzero) {
                    h.zero_mask |= (uint8_t)(1u << c);
                } else if (h.pre_diff > 0u) {
                    apply_pre_diff(work_ch[c], Lf, (int)h.pre_diff);
                }
            }

            double mode_bits = 0.0;
            for (uint8_t c = 0; c < ch; c++) {
                if ((h.zero_mask >> c) & 1u) {
                    memset(r1_ch[c], 0, (size_t)Lf * sizeof(int32_t));
                    memset(e_ch[c], 0, (size_t)Lf * sizeof(int32_t));
                    continue;
                }
                const int use_cross = (ch == 2u && c == 1u && cfg.cross_radius > 0 && ((h.zero_mask & 1u) == 0u));
                const int32_t *xref = use_cross ? work_ch[0] : NULL;
                const int32_t *r1ref = use_cross ? r1_ch[0] : NULL;
                int cr = use_cross ? cfg.cross_radius : -1;

                fit_frame_lpc(work_ch[c], xref, Lf, cfg.lpc_order, cr,
                              h.ch[c].w_lpc, &h.ch[c].q_bits, &h.ch[c].n_taps);
                predict_lpc_stage_enc(work_ch[c], xref, Lf, cfg.lpc_order, cr, &h.ch[c], r1_ch[c]);

                if ((enc_flags & NMS3_ENC_LEGACY_LTP) != 0u) {
                    fit_legacy_ltp(r1_ch[c], Lf, max_lag, &h.ch[c]);
                } else if ((enc_flags & NMS3_ENC_NO_SUB_LTP) == 0u) {
                    fit_subframe_ltp(r1_ch[c], Lf, sub_len, max_lag, &h.ch[c]);
                }

                /* Exact post-NLMS RD check: if LTP was enabled by pre-NLMS heuristic, compare against LTP-OFF! */
                int try_ltp_off = (h.ch[c].ltp_en != 0u);
                double best_ch_bits = 1e30;
                ChanHdr best_ch_hdr = h.ch[c];
                uint8_t best_xvol = h.xvol_alpha;
                int32_t *e_alt = try_ltp_off ? (int32_t *)malloc((size_t)Lf * sizeof(int32_t)) : NULL;
                int kept_first = 1;

                for (int ltp_try = 0; ltp_try <= (e_alt ? 1 : 0); ltp_try++) {
                    ChanHdr cand_ch = h.ch[c];
                    if (ltp_try == 1) {
                        cand_ch.ltp_en = 0;
                        cand_ch.ltp_legacy = 0;
                        cand_ch.voiced_mask = 0;
                    }
                    int32_t *e_dst = (ltp_try == 0) ? e_ch[c] : e_alt;
                    predict_ltp_stage_enc(r1_ch[c], Lf, sub_len, &cand_ch, r2_tmp);
                    rc = predict_nlms_stage_enc(r2_tmp, r1ref, Lf, &cfg, e_dst);
                    if (rc != NMS3_OK) break;

                    double ch_bits = 0.0;
                    uint8_t cand_xvol = h.xvol_alpha;
                    if (ch == 2u && c == 1u && ((h.zero_mask & 1u) == 0u) && (enc_flags & NMS3_ENC_NO_XVOL) == 0u) {
                        double best_c1 = 1e30;
                        uint8_t best_a = 0u;
                        ChanHdr best_ch1 = cand_ch;
                        for (uint8_t ai = 0u; ai < 4u; ai++) {
                            ChanHdr tmp_ch = cand_ch;
                            double cb = optimize_channel_rans_hdr(
                                e_dst, e_ch[0], Lf, sub_len, XVOL_WEIGHTS[ai], enc_flags, &tmp_ch);
                            if (cb < best_c1) {
                                best_c1 = cb;
                                best_a = ai;
                                best_ch1 = tmp_ch;
                            }
                        }
                        cand_xvol = best_a;
                        cand_ch = best_ch1;
                        ch_bits = best_c1;
                    } else {
                        ch_bits = optimize_channel_rans_hdr(
                            e_dst, NULL, Lf, sub_len, 0u, enc_flags, &cand_ch);
                    }
                    if (cand_ch.ltp_en) {
                        if (cand_ch.ltp_legacy) {
                            ch_bits += 96.0;
                        } else {
                            ch_bits += 64.0; /* voiced_mask u64 */
                            int prev_l = -1;
                            for (int sf = 0; sf < n_sub; sf++) {
                                if ((cand_ch.voiced_mask >> sf) & 1ULL) {
                                    int lag = (int)cand_ch.sub_lag[sf];
                                    int lb = 2;
                                    if (prev_l >= 32) {
                                        int dl = lag - prev_l;
                                        lb = (dl >= -127 && dl <= 127) ? 1 : 3;
                                    }
                                    ch_bits += (double)(lb + NMS3_LTP_TAPS) * 8.0;
                                    prev_l = lag;
                                }
                            }
                        }
                    }
                    if (ch_bits < best_ch_bits) {
                        best_ch_bits = ch_bits;
                        best_ch_hdr = cand_ch;
                        best_xvol = cand_xvol;
                        kept_first = (ltp_try == 0);
                    }
                }
                if (e_alt) {
                    if (!kept_first) memcpy(e_ch[c], e_alt, (size_t)Lf * sizeof(int32_t));
                    free(e_alt);
                }
                if (rc != NMS3_OK) break;
                h.ch[c] = best_ch_hdr;
                if (ch == 2u && c == 1u) h.xvol_alpha = best_xvol;
                mode_bits += best_ch_bits + (double)h.ch[c].n_taps * 16.0;
            }
            if (rc != NMS3_OK) break;

            if (mode_bits < best_bits) {
                best_bits = mode_bits;
                best_hdr = h;
                for (uint8_t c = 0; c < ch; c++) {
                    memcpy(best_e[c], e_ch[c], (size_t)Lf * sizeof(int32_t));
                }
            }
        }
        if (rc != NMS3_OK) break;

        rc = serialize_frame_hdr(&stream, &best_hdr, ch, n_sub);
        if (rc != NMS3_OK) break;

        for (uint8_t c = 0; c < ch && rc == NMS3_OK; c++) {
            if ((best_hdr.zero_mask >> c) & 1u) continue;
            const int32_t *e0_ref = (ch == 2u && c == 1u && ((best_hdr.zero_mask & 1u) == 0u)) ? best_e[0] : NULL;
            uint8_t xw = (e0_ref != NULL) ? XVOL_WEIGHTS[best_hdr.xvol_alpha & 3u] : 0u;
            uint8_t *rbuf = NULL;
            size_t rlen = 0u;
            rc = rans_encode_channel(best_e[c], e0_ref, Lf, sub_len, xw, &best_hdr.ch[c], &rbuf, &rlen);
            if (rc == NMS3_OK) {
                if (bv_push_le32(&stream, (uint32_t)rlen) != NMS3_OK || bv_push(&stream, rbuf, rlen) != NMS3_OK) {
                    rc = NMS3_ERR_NOMEM;
                }
                free(rbuf);
            }
        }
    }

    free(r2_tmp);
    for (uint8_t c = 0; c < ch; c++) {
        free(raw_ch[c]); free(work_ch[c]); free(r1_ch[c]); free(e_ch[c]); free(best_e[c]);
    }
    if (rc != NMS3_OK) {
        free(stream.data);
        return rc;
    }

    *out_buf = stream.data;
    *out_len = stream.size;
    return NMS3_OK;
}

int nms3_encode_pcm(
    const int32_t *pcm,
    uint32_t n_frames,
    uint32_t sr,
    uint8_t ch,
    uint8_t bits,
    uint8_t **out_buf,
    size_t *out_len
) {
    return nms3_encode_pcm_ex(pcm, n_frames, sr, ch, bits, 0u, 0u, out_buf, out_len);
}

/* ===================== Public API: Pure Integer Fixed-Point Decoder ===================== */
typedef struct {
    FrameHdr h;
    size_t ch_off[NMS3_MAX_CH];
    uint32_t ch_len[NMS3_MAX_CH];
    uint32_t i0;
    int Lf;
} DecFrameTask;

typedef struct {
    const uint8_t *buf;
    int32_t *out_pcm;
    const DecFrameTask *tasks;
    uint32_t n_blk;
    uint32_t F;
    uint8_t ch;
    CoreCfg cfg;
    atomic_uint next_fi;
    atomic_int err_rc;
} DecPoolCtx;

static int decode_one_frame(const DecPoolCtx *ctx, const DecFrameTask *tk,
                            int32_t *e_ch[NMS3_MAX_CH], int32_t *r1_ch[NMS3_MAX_CH], int32_t *c_ch[NMS3_MAX_CH]) {
    const FrameHdr *h = &tk->h;
    int Lf = tk->Lf;
    uint32_t i0 = tk->i0;
    uint8_t ch = ctx->ch;
    int rc = NMS3_OK;

    for (uint8_t c = 0; c < ch && rc == NMS3_OK; c++) {
        if ((h->zero_mask >> c) & 1u) {
            memset(e_ch[c], 0, (size_t)Lf * sizeof(int32_t));
            memset(r1_ch[c], 0, (size_t)Lf * sizeof(int32_t));
            memset(c_ch[c], 0, (size_t)Lf * sizeof(int32_t));
            continue;
        }
        const int32_t *e0_ref = (ch == 2u && c == 1u && ((h->zero_mask & 1u) == 0u)) ? e_ch[0] : NULL;
        uint8_t xw = (e0_ref != NULL) ? XVOL_WEIGHTS[h->xvol_alpha & 3u] : 0u;
        rc = rans_decode_channel(ctx->buf + tk->ch_off[c], tk->ch_len[c], e0_ref, Lf, ctx->cfg.sub_len, xw, &h->ch[c], e_ch[c]);
        if (rc != NMS3_OK) break;

        const int use_cross = (ch == 2u && c == 1u && ctx->cfg.cross_radius > 0 && ((h->zero_mask & 1u) == 0u));
        const int32_t *xref = use_cross ? c_ch[0] : NULL;
        const int32_t *r1ref = use_cross ? r1_ch[0] : NULL;
        int cr = use_cross ? ctx->cfg.cross_radius : -1;
        rc = predict_channel_decode(e_ch[c], xref, r1ref, Lf, ctx->cfg.lpc_order, cr, &h->ch[c], &ctx->cfg, r1_ch[c], c_ch[c]);
    }
    if (rc != NMS3_OK) return rc;

    if (h->pre_diff > 0u) {
        for (uint8_t c = 0; c < ch; c++) {
            if (((h->zero_mask >> c) & 1u) == 0u) {
                undo_pre_diff(c_ch[c], Lf, (int)h->pre_diff);
            }
        }
    }

    if (ch == 2u) {
        uint8_t w0 = h->wasted_lsb[0];
        uint8_t w1 = h->wasted_lsb[1];
        for (int t = 0; t < Lf; t++) {
            int32_t lv, rv;
            if (h->stereo_ms) {
                int32_t mv = c_ch[0][t];
                int32_t sv = c_ch[1][t];
                rv = sub_u32_wrap(mv, asr1_i32(sv));
                lv = add_u32_wrap(rv, sv);
            } else {
                lv = c_ch[0][t];
                rv = c_ch[1][t];
            }
            if (w0 > 0u) lv = (int32_t)((uint32_t)lv << w0);
            if (w1 > 0u) rv = (int32_t)((uint32_t)rv << w1);
            ctx->out_pcm[2u * (size_t)(i0 + (uint32_t)t) + 0u] = lv;
            ctx->out_pcm[2u * (size_t)(i0 + (uint32_t)t) + 1u] = rv;
        }
    } else {
        for (int t = 0; t < Lf; t++) {
            size_t base = (size_t)(i0 + (uint32_t)t) * ch;
            for (uint8_t c = 0; c < ch; c++) {
                int32_t v = c_ch[c][t];
                uint8_t wc = h->wasted_lsb[c];
                if (wc > 0u) v = (int32_t)((uint32_t)v << wc);
                ctx->out_pcm[base + c] = v;
            }
        }
    }
    return NMS3_OK;
}

static void *dec_worker_fn(void *arg) {
    DecPoolCtx *ctx = (DecPoolCtx *)arg;
    int32_t *e_ch[NMS3_MAX_CH];
    int32_t *r1_ch[NMS3_MAX_CH];
    int32_t *c_ch[NMS3_MAX_CH];
    int alloc_ok = 1;
    for (uint8_t c = 0; c < ctx->ch; c++) {
        e_ch[c] = (int32_t *)malloc((size_t)ctx->F * sizeof(int32_t));
        r1_ch[c] = (int32_t *)malloc((size_t)ctx->F * sizeof(int32_t));
        c_ch[c] = (int32_t *)malloc((size_t)ctx->F * sizeof(int32_t));
        if (!e_ch[c] || !r1_ch[c] || !c_ch[c]) alloc_ok = 0;
    }
    if (!alloc_ok) {
        int expected = NMS3_OK;
        atomic_compare_exchange_strong(&ctx->err_rc, &expected, NMS3_ERR_NOMEM);
    } else {
        for (;;) {
            if (atomic_load_explicit(&ctx->err_rc, memory_order_relaxed) != NMS3_OK) break;
            uint32_t fi = atomic_fetch_add_explicit(&ctx->next_fi, 1u, memory_order_relaxed);
            if (fi >= ctx->n_blk) break;
            int rc = decode_one_frame(ctx, &ctx->tasks[fi], e_ch, r1_ch, c_ch);
            if (rc != NMS3_OK) {
                int expected = NMS3_OK;
                atomic_compare_exchange_strong(&ctx->err_rc, &expected, rc);
                break;
            }
        }
    }
    for (uint8_t c = 0; c < ctx->ch; c++) { free(e_ch[c]); free(r1_ch[c]); free(c_ch[c]); }
    return NULL;
}

int nms3_decode_pcm(
    const uint8_t *buf,
    size_t len,
    int32_t *out_pcm,
    uint32_t n_frames,
    uint32_t sr,
    uint8_t ch,
    uint8_t bits
) {
    if (!buf || len < NMS3_GHDR_SIZE || ch < 1u || ch > NMS3_MAX_CH) {
        return NMS3_ERR_ARG;
    }
    if (n_frames > 0u && !out_pcm) {
        return NMS3_ERR_ARG;
    }

    ensure_rans_models();

    uint32_t magic = rd_le32(buf + 0);
    uint32_t h_frames = rd_le32(buf + 4);
    uint32_t h_sr = rd_le32(buf + 8);
    uint8_t h_ch = buf[12];
    uint8_t h_bits = buf[13];
    uint8_t h_ver = buf[14];
    uint8_t h_flags = buf[15];
    uint32_t F = rd_le32(buf + 16);
    uint8_t lpc_order = buf[20];
    uint8_t cross_r = buf[21];
    uint8_t sub_log2 = buf[22];
    uint8_t nlms_mode = buf[23];

    if (magic != NMS3_MAGIC_U32 || h_ver != 1u || h_flags != 0u) return NMS3_ERR_FORMAT;
    if (h_frames != n_frames || h_ch != ch || h_bits != bits) return NMS3_ERR_FORMAT;
    if (sr != 0u && h_sr != sr) return NMS3_ERR_FORMAT;
    if (F < 256u || F > 65536u || lpc_order > NMS3_MAX_TAPS || cross_r > 24u) return NMS3_ERR_FORMAT;
    if (sub_log2 < 7u || sub_log2 > 16u || nlms_mode > 2u) return NMS3_ERR_FORMAT;

    int sub_len = 1 << sub_log2;
    if (((int)F + sub_len - 1) / sub_len > NMS3_MAX_SUB) return NMS3_ERR_FORMAT;

    if (n_frames == 0u) {
        return (len == NMS3_GHDR_SIZE) ? NMS3_OK : NMS3_ERR_FORMAT;
    }

    uint32_t n_blk = (n_frames + F - 1u) / F;
    DecFrameTask *tasks = (DecFrameTask *)calloc((size_t)n_blk, sizeof(DecFrameTask));
    if (!tasks) return NMS3_ERR_NOMEM;

    size_t pos = NMS3_GHDR_SIZE;
    int rc = NMS3_OK;
    for (uint32_t fi = 0; fi < n_blk; fi++) {
        uint32_t i0 = fi * F;
        int Lf = (int)((n_frames - i0 > F) ? F : (n_frames - i0));
        int n_sub = (Lf + sub_len - 1) / sub_len;
        tasks[fi].i0 = i0;
        tasks[fi].Lf = Lf;
        rc = deserialize_frame_hdr(buf, len, &pos, ch, n_sub, &tasks[fi].h);
        if (rc != NMS3_OK) break;
        for (uint8_t c = 0; c < ch; c++) {
            if ((tasks[fi].h.zero_mask >> c) & 1u) {
                tasks[fi].ch_off[c] = 0u;
                tasks[fi].ch_len[c] = 0u;
                continue;
            }
            if (pos + 4u > len) { rc = NMS3_ERR_TRUNC; break; }
            uint32_t rlen = rd_le32(buf + pos);
            pos += 4u;
            if (pos + rlen > len) { rc = NMS3_ERR_TRUNC; break; }
            tasks[fi].ch_off[c] = pos;
            tasks[fi].ch_len[c] = rlen;
            pos += rlen;
        }
        if (rc != NMS3_OK) break;
    }
    if (rc == NMS3_OK && pos != len) {
        rc = NMS3_ERR_FORMAT;
    }
    if (rc != NMS3_OK) {
        free(tasks);
        return rc;
    }

    DecPoolCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.buf = buf;
    ctx.out_pcm = out_pcm;
    ctx.tasks = tasks;
    ctx.n_blk = n_blk;
    ctx.F = F;
    ctx.ch = ch;
    ctx.cfg.lpc_order = (int)lpc_order;
    ctx.cfg.cross_radius = (int)cross_r;
    ctx.cfg.sub_len = sub_len;
    ctx.cfg.nlms_mode = (int)nlms_mode;
    ctx.cfg.nlms1_taps = 16;
    ctx.cfg.nlms1_mu_q16 = 2400;
    ctx.cfg.nlms2_taps = 48;
    ctx.cfg.nlms2_mu_q16 = 768;
    atomic_init(&ctx.next_fi, 0u);
    atomic_init(&ctx.err_rc, NMS3_OK);

#if !defined(_WIN32)
    int n_thr = 1;
    if (n_blk >= 4u) {
        const char *env_t = getenv("NMS3_THREADS");
        if (env_t && env_t[0] != '\0') {
            n_thr = atoi(env_t);
        } else {
            long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
            n_thr = (ncpu > 1) ? (int)ncpu : 1;
        }
        if (n_thr > 8) n_thr = 8;
        if (n_thr > (int)n_blk) n_thr = (int)n_blk;
        if (n_thr < 1) n_thr = 1;
    }
    if (n_thr > 1) {
        pthread_t th[8];
        int spawned = 0;
        for (int i = 0; i < n_thr - 1; i++) {
            if (pthread_create(&th[spawned], NULL, dec_worker_fn, &ctx) == 0) spawned++;
        }
        dec_worker_fn(&ctx);
        for (int i = 0; i < spawned; i++) pthread_join(th[i], NULL);
    } else {
        dec_worker_fn(&ctx);
    }
#else
    dec_worker_fn(&ctx);
#endif

    rc = atomic_load(&ctx.err_rc);
    free(tasks);
    return rc;
}

void nms3_free(void *ptr) {
    free(ptr);
}

/* ===================== Deterministic Fixed-Point 16-Tap Sinc Warp + FIR-9 ===================== */
static inline int64_t clamp_ref_idx(int64_t idx, uint32_t ref_len) {
    if (idx < 0) return 0;
    if (idx >= (int64_t)ref_len) return (int64_t)ref_len - 1;
    return idx;
}

static inline int32_t clamp_bits_i32(int64_t v, uint8_t bits) {
    if (bits == 0u) {
        if (v > 2147483647LL) return 2147483647;
        if (v < -2147483648LL) return (-2147483647 - 1);
        return (int32_t)v;
    }
    int64_t lo = -(1LL << (bits - 1u));
    int64_t hi = (1LL << (bits - 1u)) - 1LL;
    if (v < lo) return (int32_t)lo;
    if (v > hi) return (int32_t)hi;
    return (int32_t)v;
}

/* Exact zero-overflow wide-integer phase calculation:
 * computes floor((src_start_q32 + n * rate_q32) / 2^32) and exact 32-bit frac [0..2^32-1].
 * NEVER accumulates pos += rate, and cannot overflow 64-bit even for n > 16,000,000!
 */
static inline void calc_warp_pos(
    int64_t src_start_q32,
    int64_t n,
    uint64_t rate_q32,
    int64_t *out_idx,
    uint32_t *out_frac
) {
    int64_t start_i = asr_i64(src_start_q32, 32);
    uint64_t start_f = (uint64_t)src_start_q32 & 0xFFFFFFFFULL;
    uint64_t r_hi = rate_q32 >> 32;
    uint64_t r_lo = rate_q32 & 0xFFFFFFFFULL;

    if (n >= 0) {
        uint64_t un = (uint64_t)n;
        uint64_t lo_prod = un * r_lo;
        uint64_t frac_sum = start_f + (lo_prod & 0xFFFFFFFFULL);
        uint64_t carry = (lo_prod >> 32) + (frac_sum >> 32);
        *out_idx = start_i + (int64_t)(un * r_hi + carry);
        *out_frac = (uint32_t)(frac_sum & 0xFFFFFFFFULL);
    } else {
        uint64_t un = (uint64_t)(-n);
        uint64_t lo_prod = un * r_lo;
        uint64_t sub_f = lo_prod & 0xFFFFFFFFULL;
        uint64_t borrow = lo_prod >> 32;
        uint64_t frac_res;
        if (start_f >= sub_f) {
            frac_res = start_f - sub_f;
        } else {
            frac_res = (start_f + 0x100000000ULL) - sub_f;
            borrow += 1ULL;
        }
        *out_idx = start_i - (int64_t)(un * r_hi + borrow);
        *out_frac = (uint32_t)(frac_res & 0xFFFFFFFFULL);
    }
}

static void warp_one_sample(
    const int32_t *ref_pcm,
    uint32_t ref_len,
    uint8_t ch,
    int64_t src_start_q32,
    int64_t n,
    uint64_t rate_q32,
    int band,
    int32_t *dst_sample
) {
    int64_t idx = 0;
    uint32_t frac = 0u;
    calc_warp_pos(src_start_q32, n, rate_q32, &idx, &frac);

    /* Fast exact-identity path when band==0 and frac==0 */
    if (band == 0 && frac == 0u) {
        int64_t ci = clamp_ref_idx(idx, ref_len);
        const int32_t *sp = ref_pcm + (size_t)ci * ch;
        for (uint8_t c = 0; c < ch; c++) dst_sample[c] = sp[c];
        return;
    }

    uint32_t ph = frac >> 24;              /* 0..255 */
    int64_t alpha = (int64_t)((frac >> 9) & 0x7FFFu); /* 0..32767 (Q15) */
    int64_t oma = 32768LL - alpha;
    const int32_t *lut0 = NMS3_SINC_LUT[band][ph];
    const int32_t *lut1 = NMS3_SINC_LUT[band][ph + 1u];

    int64_t acc[NMS3_MAX_CH];
    for (uint8_t c = 0; c < ch; c++) acc[c] = 0;

    for (int kt = 0; kt < NMS3_SINC_TAPS; kt++) {
        int64_t h = asr_i64((int64_t)lut0[kt] * oma + (int64_t)lut1[kt] * alpha + 16384LL, 15);
        int64_t si = clamp_ref_idx(idx + (int64_t)kt - 7LL, ref_len);
        const int32_t *sp = ref_pcm + (size_t)si * ch;
        for (uint8_t c = 0; c < ch; c++) {
            acc[c] += h * (int64_t)sp[c];
        }
    }

    for (uint8_t c = 0; c < ch; c++) {
        dst_sample[c] = (int32_t)asr_i64(acc[c] + 16384LL, 15);
    }
}

int nms3_warp_predict_ex(
    const int32_t *ref_pcm,
    uint32_t ref_len,
    uint32_t out_len,
    uint8_t ch,
    uint8_t bits,
    int64_t src_start_q32,
    uint64_t rate_q32,
    const int16_t *fir9_w,
    uint8_t fir_qbits,
    int32_t *pred_out
) {
    if (!ref_pcm || !pred_out || ref_len == 0u || ch < 1u || ch > NMS3_MAX_CH) {
        return NMS3_ERR_ARG;
    }
    if (out_len == 0u) return NMS3_OK;
    if (bits != 0u && bits != 8u && bits != 16u && bits != 24u) {
        return NMS3_ERR_ARG;
    }

    uint8_t qbits = (fir_qbits == 0u) ? 15u : fir_qbits;
    if (qbits < 8u || qbits > 15u) return NMS3_ERR_ARG;

    /* Select anti-aliasing sinc cutoff band deterministically from rate_q32 */
    int band = 0;
    if (rate_q32 <= ((1ULL << 32) + (1ULL << 27))) {
        band = 0; /* <= 1.03125x: cutoff 1.00 (exact identity at phase 0!) */
    } else if (rate_q32 <= ((1ULL << 32) + (1ULL << 29))) {
        band = 1; /* <= 1.125x: cutoff 0.90 */
    } else if (rate_q32 <= ((1ULL << 32) + (9ULL << 28))) {
        band = 2; /* <= 1.28125x: cutoff 0.80 (Nightcore 1.25x!) */
    } else {
        band = 3; /* > 1.28125x: cutoff 0.65 (Speed Shoes / fast Nightcore!) */
    }

    /* Fast path: no FIR-9 (warp only) */
    if (!fir9_w || (ch != 1u && ch != 2u)) {
        int32_t tmp[NMS3_MAX_CH];
        for (uint32_t t = 0; t < out_len; t++) {
            warp_one_sample(ref_pcm, ref_len, ch, src_start_q32, (int64_t)t, rate_q32, band, tmp);
            int32_t *op = pred_out + (size_t)t * ch;
            for (uint8_t c = 0; c < ch; c++) {
                op[c] = clamp_bits_i32((int64_t)tmp[c], bits);
            }
        }
        return NMS3_OK;
    }

    /* With FIR-9: maintain a tiny 9-sample sliding ring buffer of warped samples (zero heap alloc!) */
    int32_t ring[9][2];
    for (int k = -4; k <= 4; k++) {
        warp_one_sample(ref_pcm, ref_len, ch, src_start_q32, (int64_t)k, rate_q32, band, ring[k + 4]);
    }

    int64_t half_q = 1LL << (qbits - 1u);
    int head = 0; /* ring[(head + k) % 9] corresponds to offset k-4 for current t */

    for (uint32_t t = 0; t < out_len; t++) {
        if (ch == 2u) {
            int64_t acc0 = 0, acc1 = 0;
            const int16_t *w00 = fir9_w + 0;
            const int16_t *w01 = fir9_w + 9;
            const int16_t *w10 = fir9_w + 18;
            const int16_t *w11 = fir9_w + 27;
            for (int k = 0; k < 9; k++) {
                int ri = head + k;
                if (ri >= 9) ri -= 9;
                int64_t s0 = (int64_t)ring[ri][0];
                int64_t s1 = (int64_t)ring[ri][1];
                acc0 += (int64_t)w00[k] * s0 + (int64_t)w01[k] * s1;
                acc1 += (int64_t)w10[k] * s0 + (int64_t)w11[k] * s1;
            }
            pred_out[2u * (size_t)t + 0u] = clamp_bits_i32(asr_i64(acc0 + half_q, (int)qbits), bits);
            pred_out[2u * (size_t)t + 1u] = clamp_bits_i32(asr_i64(acc1 + half_q, (int)qbits), bits);
        } else {
            int64_t acc0 = 0;
            for (int k = 0; k < 9; k++) {
                int ri = head + k;
                if (ri >= 9) ri -= 9;
                acc0 += (int64_t)fir9_w[k] * (int64_t)ring[ri][0];
            }
            pred_out[t] = clamp_bits_i32(asr_i64(acc0 + half_q, (int)qbits), bits);
        }

        /* Advance sliding ring by 1 sample for next t */
        if (t + 1u < out_len) {
            warp_one_sample(ref_pcm, ref_len, ch, src_start_q32, (int64_t)t + 5LL, rate_q32, band, ring[head]);
            head++;
            if (head == 9) head = 0;
        }
    }

    return NMS3_OK;
}

int nms3_warp_predict(
    const int32_t *ref_pcm,
    uint32_t ref_len,
    uint32_t out_len,
    uint8_t ch,
    uint8_t bits,
    int64_t src_start_q32,
    uint64_t rate_q32,
    const int16_t *fir9_q15,
    int32_t *pred_out
) {
    return nms3_warp_predict_ex(ref_pcm, ref_len, out_len, ch, bits, src_start_q32, rate_q32, fir9_q15, 15u, pred_out);
}
