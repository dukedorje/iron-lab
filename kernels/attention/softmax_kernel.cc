//===- softmax_kernel.cc --------------------------------------------*- C++ -*-===//
//
// Softmax along the D (attention dimension) axis.  Computes ONE row per call.
//
//   in [D]       int8        one row of attention scores; zero-point
//                              subtracted on the host so we run signed.
//   out[D]       int8        one row of softmax output, requantized to int8.
//
// Three-pass algorithm per row:
//   1. Find max across D elements (numerical stability).
//   2. Compute exp(x - max) for each element, accumulate sum.
//   3. Divide each exp by sum, requantize to int8.
//
// Layout details:
//   - D = attention dimension (configurable, default 64 for smoke test).
//   - Scalar version uses aie_exp() (Peano has no float libm).
//
// Tile DM budget (D=64):
//   Input  ObjectFifo: D int8  = 64 B, depth=2 -> 128 B
//   Output ObjectFifo: D int8  = 64 B, depth=2 -> 128 B
//   Float scratch (on stack): D * 4 = 256 B
//   Total: ~512 B -- trivially under the 64 KB AIE2P tile DM limit.
//
// Two implementations:
//   * softmax_step_scalar  -- explicit loops, derisks layout end-to-end.
//   * softmax_step_vector  -- TODO: vectorized with aie::load_v / reduce_max.
//                             Requires a polynomial or LUT approximation for
//                             exp() since AIE2P lacks a native exp intrinsic.
//                             For small D (64-256), the scalar path is adequate
//                             as softmax is memory-bound at these sizes.
// The Python wrapper imports `softmax_step`; flip the build-time
// SOFTMAX_SCALAR define to fall back to the scalar version if the
// intrinsics path hits a Peano codegen issue.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

#include <aie_api/aie.hpp>

// Peano's AIE2P libc++ has no expf. Range-reduced Taylor is enough for smoke.
static inline float aie_exp(float x) {
    if (x > 16.0f)
        return 8886110.5f;
    if (x < -16.0f)
        return 0.0f;
    const float ln2 = 0.69314718056f;
    const float inv_ln2 = 1.44269504089f;
    float nf = x * inv_ln2;
    int n = (int)(nf >= 0.0f ? nf + 0.5f : nf - 0.5f);
    float r = x - (float)n * ln2;
    float r2 = r * r;
    float er = 1.0f + r + r2 * (0.5f + r * (1.0f / 6.0f + r * (1.0f / 24.0f + r / 120.0f)));
    union {
        float f;
        int32_t i;
    } u;
    u.f = er;
    u.i += n << 23;
    return u.f;
}

// ------------------------------------------------------------------ scalar --
static inline int8_t sat8(int32_t v) {
  if (v >  127) return  127;
  if (v < -128) return -128;
  return static_cast<int8_t>(v);
}

extern "C" void softmax_step_scalar(int8_t  *restrict in,
                                    int8_t  *restrict out,
                                    int32_t          D,
                                    int32_t          in_zp,
                                    float            out_scale)
{
  // Pass 1: dequantize and find max
  float max_val = static_cast<float>(in[0] - in_zp);
  for (int d = 1; d < D; ++d) {
    float v = static_cast<float>(in[d] - in_zp);
    if (v > max_val) max_val = v;
  }

  // Pass 2: exp(x - max) and sum
  float exp_sum = 0.0f;
  // Use a stack buffer for exp values; D is small (64-256 typical).
  // AIE2P stack is in tile DM, which has 64 KB budget.
  float exp_buf[1024];  // max supported D
  for (int d = 0; d < D; ++d) {
    float v = static_cast<float>(in[d] - in_zp) - max_val;
    float e = aie_exp(v);
    exp_buf[d] = e;
    exp_sum += e;
  }

  // Pass 3: normalise and requantize
  float inv_sum = 1.0f / exp_sum;
  for (int d = 0; d < D; ++d) {
    float prob = exp_buf[d] * inv_sum;
    float scaled = prob / out_scale;
    int32_t rounded = static_cast<int32_t>(scaled + 0.5f);
    out[d] = sat8(rounded);
  }
}

// ------------------------------------------------------------------ vector --
// TODO: Vectorized softmax using aie::load_v and aie::reduce_max.
// Strategy for exp() approximation on AIE2P (no native exp intrinsic):
//   Option A: Polynomial approximation (e.g. degree-4 minimax on [-max_range, 0])
//   Option B: Fixed-point LUT with linear interpolation
//   Option C: Pade approximant for exp() in float16/bfloat16
// For now, delegate to the scalar path. The vector path will matter when
// D > 256 or when softmax becomes a throughput bottleneck.
extern "C" void softmax_step_vector(int8_t  *restrict in,
                                    int8_t  *restrict out,
                                    int32_t          D,
                                    int32_t          in_zp,
                                    float            out_scale)
{
  // Placeholder: fall back to scalar until exp() approximation is implemented.
  softmax_step_scalar(in, out, D, in_zp, out_scale);
}

// ----------------------------------------------------------------- dispatch --
extern "C" void softmax_step(int8_t  *restrict in,
                             int8_t  *restrict out,
                             int32_t          D,
                             int32_t          in_zp,
                             float            out_scale)
{
#ifdef SOFTMAX_SCALAR
  softmax_step_scalar(in, out, D, in_zp, out_scale);
#else
  softmax_step_vector(in, out, D, in_zp, out_scale);
#endif
}
