// nref3_core.h — Pure-integer Byte-Backed 4-Bit Dual-MoE 2x Super-Resolution + RE2-Interlace Engine.
// Zero floating-point math; 100% bit-exact across x86-64 and ARM64 NEON SDOT (armv8.2-a+dotprod).
#ifndef NREF3_CORE_H
#define NREF3_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NREF3_MODE_FULL          0  /* Full NRef v3 W4A8 Dual-MoE on every frame */
#define NREF3_MODE_RE2_1IN2      1  /* RE2-N64 Smart 1-in-2: even=NRef v3, odd=MV-warped HR detail + conf gate */
#define NREF3_MODE_RE2_ADAPTIVE  2  /* RE2 Adaptive: reuse warped HR detail while >=80% matches (max gap 4) */

typedef struct nref3_model nref3_model;
typedef struct nref3_session nref3_session;

/* Load an immutable NREF3V01 binary from memory (unpacks 4-bit weights once into byte-backed int8). */
nref3_model* nref3_load_mem(const uint8_t* data, size_t len);
void nref3_free(nref3_model* m);

/* Create a stateful per-video 2x upscaler session (reuses scratch buffers & temporal HR detail cache). */
nref3_session* nref3_session_create(const nref3_model* m, int lr_w, int lr_h, int mode, int threads);
void nref3_session_reset(nref3_session* s);
void nref3_session_destroy(nref3_session* s);

/* Upscale one RGB24 frame (lr_w x lr_h -> 2*lr_w x 2*lr_h) into out_hr (must hold 4*lr_w*lr_h*3 bytes).
 * Returns 1 if neural net ran on this frame, 0 if RE2 temporal detail warp ran, -1 on error. */
int nref3_session_upscale(nref3_session* s, const uint8_t* lr_rgb, uint8_t* out_hr);

#ifdef __cplusplus
}
#endif

#endif /* NREF3_CORE_H */
