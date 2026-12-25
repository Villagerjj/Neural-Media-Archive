/* Portable Pure-C11 Fixed-Point Lossless Audio Core (.nms v3 / NAA00003)
 *
 * Decoder path uses 100% deterministic integer arithmetic (ZERO floating-point math)
 * so x86-64, Android arm64-v8a, and Android x86_64 produce bit-for-bit identical PCM.
 */
#ifndef NMS3_CORE_H
#define NMS3_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return codes */
#define NMS3_OK          0
#define NMS3_ERR_ARG    -1
#define NMS3_ERR_NOMEM  -2
#define NMS3_ERR_FORMAT -3
#define NMS3_ERR_TRUNC  -4

/* Encoder flags for nms3_encode_pcm_ex (0 = full production v3 codec) */
#define NMS3_ENC_NO_WASTED_LSB  (1u << 0)
#define NMS3_ENC_NO_XVOL        (1u << 1)
#define NMS3_ENC_NO_SUB_LTP     (1u << 2)
#define NMS3_ENC_NO_SUB_SHAPE   (1u << 3)
#define NMS3_ENC_NO_SUB_RESEED  (1u << 4)
#define NMS3_ENC_LEGACY_LTP     (1u << 5) /* single frame-level 5-tap LTP (for ablation) */

/* Encode interleaved signed int32 PCM [n_frames * ch] into a self-contained N3C1 bitstream.
 * Supports ch in 1..8, bits in {8, 16, 24}, any sample rate (8..192 kHz),
 * and signed residuals wider than bits (up to +-2^25).
 * Caller must release *out_buf with nms3_free().
 */
int nms3_encode_pcm(
    const int32_t *pcm,
    uint32_t n_frames,
    uint32_t sr,
    uint8_t ch,
    uint8_t bits,
    uint8_t **out_buf,
    size_t *out_len
);

/* Extended encoder allowing custom frame_size (0 = default 32768) and ablation flags. */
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
);

/* Pure deterministic fixed-point integer decoder (ZERO floating-point math!).
 * Decodes buf[0..len) into caller-allocated out_pcm[n_frames * ch].
 */
int nms3_decode_pcm(
    const uint8_t *buf,
    size_t len,
    int32_t *out_pcm,
    uint32_t n_frames,
    uint32_t sr,
    uint8_t ch,
    uint8_t bits
);

/* Free buffer allocated by nms3_encode_pcm / nms3_encode_pcm_ex. */
void nms3_free(void *ptr);

/* Deterministic fixed-point 16-tap windowed-sinc resampler + optional FIR-9 predictor.
 * ZERO floating-point math: bit-identical across x86-64 and ARM64!
 * - ref_pcm: interleaved reference PCM [ref_len * ch]
 * - out_len: number of output frames to predict
 * - ch: 1..8 (FIR-9 supported for ch=1 [9 taps] and ch=2 [2*2*9=36 taps])
 * - bits: 8, 16, 24 (clamps output to signed bits-bit range), or 0 for unclamped
 * - src_start_q32: signed Q32.32 starting sample coordinate in ref_pcm
 * - rate_q32: unsigned Q32.32 step per output frame (1ULL << 32 == 1.0x)
 * - fir9_q15: optional Q15 FIR-9 weights [oc * ch * 9 + ic * 9 + k] for k=0..8 (offset k-4),
 *             or NULL for identity (warp only).
 * - pred_out: caller-allocated interleaved output [out_len * ch].
 */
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
);

/* Same as nms3_warp_predict, with configurable FIR-9 Q-shift (fir_qbits in 8..15; 0 -> 15).
 * Lower Q-shift (e.g. 12 or 13) allows > 1.0x gain between remasters without clipping int16.
 */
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
);

#ifdef __cplusplus
}
#endif

#endif /* NMS3_CORE_H */
