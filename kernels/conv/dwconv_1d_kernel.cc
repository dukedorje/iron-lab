//===- dwconv_1d_kernel.cc -----------------------------------------*- C++ -*-===//
//
// Depthwise 1D convolution along the time axis for the parakeet conformer's
// first conv layer.  Computes ONE output timestep per call.
//
//   win[K, C]      int8        K consecutive input timesteps (host pre-pads
//                                with K-1 leading zeros so windows are
//                                strictly causal); zero-points already
//                                subtracted on the host so we run signed.
//   w  [K, C]      int8        depthwise weights, K-major (matches the
//                                window's K-major walk); zero-points
//                                subtracted host-side.
//   out[C]         int8        one output row, requantized to int8.
//
// Layout details:
//   - C = 1024 channels, K = 9 taps.
//   - Channel axis is split into VEC=64-lane vectors -> 16 vector lanes
//     per row.
//   - Per output timestep:
//         for v = 0..15 (VECS_PER_ROW):
//             acc[v] = 0
//             for k = 0..K-1:
//                 acc[v] += win[k, v*VEC..v*VEC+VEC-1]
//                         * w  [k, v*VEC..v*VEC+VEC-1]
//             out[v*VEC..] = saturate( (acc[v] + bias) >> shift )
//     This is the natural element-wise depthwise MAC on AIE2P; channels
//     are independent so we just have C parallel dot-products of length K.
//
// Two implementations:
//   * dwconv_1d_step_scalar  -- triple loop, derisks layout end-to-end.
//   * dwconv_1d_step         -- vectorized with aie::vector<int8, 64>.
// The Python wrapper imports `dwconv_1d_step`; flip the build-time
// DWCONV_SCALAR define to fall back to the scalar version if the
// intrinsics path hits a Peano codegen issue.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

#include <aie_api/aie.hpp>

constexpr int VEC = 64;
constexpr int C   = 1024;
constexpr int K   = 9;
constexpr int VECS_PER_ROW = C / VEC; // 16

// ------------------------------------------------------------------ scalar --
static inline int8_t sat8(int32_t v) {
  if (v >  127) return  127;
  if (v < -128) return -128;
  return static_cast<int8_t>(v);
}

extern "C" void dwconv_1d_step_scalar(int8_t  *restrict win, // (K, C)
                                      int8_t  *restrict w,   // (K, C)
                                      int8_t  *restrict out, // (C,)
                                      int32_t           shift,
                                      int32_t           bias)
{
  for (int c = 0; c < C; ++c) {
    int32_t acc = 0;
    for (int k = 0; k < K; ++k) {
      acc += static_cast<int32_t>(win[k * C + c]) *
             static_cast<int32_t>(w  [k * C + c]);
    }
    int32_t rounded = (acc + bias) >> shift;
    out[c] = sat8(rounded);
  }
}

// ------------------------------------------------------------------ vector --
extern "C" void dwconv_1d_step_vector(int8_t  *restrict win,
                                      int8_t  *restrict w,
                                      int8_t  *restrict out,
                                      int32_t           shift,
                                      int32_t           bias)
{
  ::aie::set_saturation(::aie::saturation_mode::saturate);
  ::aie::set_rounding(::aie::rounding_mode::symmetric_inf);

  ::aie::accum<acc32, VEC> bias_acc;
  bias_acc.from_vector(::aie::broadcast<int32_t, VEC>(bias));

  for (int v = 0; v < VECS_PER_ROW; ++v) {
    int8_t *restrict ip = win + v * VEC;
    int8_t *restrict wp = w   + v * VEC;

    // Initialize accumulator with k=0 contribution to avoid a spurious
    // mac-from-zero (lets Peano fold into a single mul on the first lane).
    ::aie::vector<int8_t, VEC> a0 = ::aie::load_v<VEC>(ip);
    ::aie::vector<int8_t, VEC> b0 = ::aie::load_v<VEC>(wp);
    ::aie::accum<acc32, VEC> acc = ::aie::mul(a0, b0);

    // K=9 -> 8 trailing macs, fully unrolled.
    #pragma clang loop unroll(full)
    for (int k = 1; k < K; ++k) {
      ::aie::vector<int8_t, VEC> ak = ::aie::load_v<VEC>(ip + k * C);
      ::aie::vector<int8_t, VEC> bk = ::aie::load_v<VEC>(wp + k * C);
      acc = ::aie::mac(acc, ak, bk);
    }

    acc = ::aie::add(acc, bias_acc);
    ::aie::vector<int8_t, VEC> o = acc.to_vector<int8_t>(shift);
    ::aie::store_v(out + v * VEC, o);
  }
}

// ----------------------------------------------------------------- dispatch --
extern "C" void dwconv_1d_step(int8_t  *restrict win,
                               int8_t  *restrict w,
                               int8_t  *restrict out,
                               int32_t           shift,
                               int32_t           bias)
{
#ifdef DWCONV_SCALAR
  dwconv_1d_step_scalar(win, w, out, shift, bias);
#else
  dwconv_1d_step_vector(win, w, out, shift, bias);
#endif
}
