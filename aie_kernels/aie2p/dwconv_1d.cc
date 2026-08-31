//===- dwconv_1d_kernel.cc -----------------------------------------*- C++ -*-===//
//
// Depthwise 1D convolution along the time axis for the parakeet conformer's
// first conv layer.  Computes ONE output timestep per call.
//
//   win[K, C]      int8        K consecutive input timesteps (host pre-pads
//                                with K-1 leading zeros so windows are
//                                strictly causal); zero-points already
//                                subtracted on the host so we run signed.
//   w  [K, C]      int16       depthwise weights, K-major (matches the
//                                window's K-major walk); zero-points
//                                subtracted host-side.  INT16 avoids the
//                                single parakeet weight that clips when cast
//                                to int8 (w=0, zp=197 -> signed=-197).
//   out[C]         int8        one output row, saturated to int8.
//
// Layout details:
//   - C = 1024 channels, K = 9 taps.
//   - VEC = 64: activation vector width (int8 lanes).  After unpacking to
//     int16 we still have 64 lanes -- AIE2P supports int16 x int16 -> acc32
//     with mul_elem_64 (64-lane int16 vector).
//   - Weight vector width is also 64 int16 lanes (128 bytes).  Each row of
//     weights spans C/VEC = 16 vectors; weights buffer is K * C int16 =
//     18432 bytes.
//
// Tile DM budget (Story 2.3, INT16 weights):
//   Input  ObjectFifo: (K=9, C=1024) int8  =  9216 B, depth=2 -> 18432 B
//   Output ObjectFifo: (1,   C=1024) int8  =  1024 B, depth=2 ->  2048 B
//   Weight ObjectFifo: (K=9, C=1024) int16 = 18432 B, depth=1 -> 18432 B
//   Total: ~38 KB -- comfortably under the 64 KB AIE2P tile DM limit.
//
// Two implementations:
//   * dwconv_1d_step_scalar  -- triple loop, derisks layout end-to-end.
//   * dwconv_1d_step         -- vectorized: unpack int8 -> int16, then
//                               int16 x int16 -> acc32.
// The Python wrapper imports `dwconv_1d_step`; flip the build-time
// DWCONV_SCALAR define to fall back to the scalar version if the
// intrinsics path hits a Peano codegen issue.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

#include <aie_api/aie.hpp>

constexpr int VEC = 64;          // int8 lanes per activation vector
constexpr int C   = 1024;
constexpr int K   = 9;
constexpr int VECS_PER_ROW = C / VEC; // 16

// ------------------------------------------------------------------ scalar --
static inline int8_t sat8(int32_t v) {
  if (v >  127) return  127;
  if (v < -128) return -128;
  return static_cast<int8_t>(v);
}

extern "C" void dwconv_1d_step_scalar(int8_t   *restrict win, // (K, C) int8
                                      int16_t  *restrict w,   // (K, C) int16
                                      int8_t   *restrict out, // (C,)   int8
                                      int32_t            shift,
                                      int32_t            bias)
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
// int8 activations x int16 weights -> acc32.
// Strategy: load VEC=64 int8 activations, unpack to int16 (same lane count),
// then mul/mac with the 64-lane int16 weight vector -> acc32<64>.
// AIE2P supports mul_elem_64 for int16 x int16 -> acc32 (64 lanes).
extern "C" void dwconv_1d_step_vector(int8_t   *restrict win,
                                      int16_t  *restrict w,
                                      int8_t   *restrict out,
                                      int32_t            shift,
                                      int32_t            bias)
{
  ::aie::set_saturation(::aie::saturation_mode::saturate);
  ::aie::set_rounding(::aie::rounding_mode::symmetric_inf);

  ::aie::accum<acc32, VEC> bias_acc;
  bias_acc.from_vector(::aie::broadcast<int32_t, VEC>(bias));

  for (int v = 0; v < VECS_PER_ROW; ++v) {
    int8_t  *restrict ip = win + v * VEC;
    int16_t *restrict wp = w   + v * VEC;

    // k=0: unpack int8 -> int16, then mul int16 x int16 -> acc32
    ::aie::vector<int16_t, VEC> a0 = ::aie::unpack(::aie::load_v<VEC>(ip));
    ::aie::vector<int16_t, VEC> b0 = ::aie::load_v<VEC>(wp);
    ::aie::accum<acc32, VEC> acc = ::aie::mul(a0, b0);

    // k=1..K-1: mac, fully unrolled
    #pragma clang loop unroll(full)
    for (int k = 1; k < K; ++k) {
      ::aie::vector<int16_t, VEC> ak = ::aie::unpack(::aie::load_v<VEC>(ip + k * C));
      ::aie::vector<int16_t, VEC> bk = ::aie::load_v<VEC>(wp + k * C);
      acc = ::aie::mac(acc, ak, bk);
    }

    acc = ::aie::add(acc, bias_acc);
    ::aie::vector<int8_t, VEC> o = acc.to_vector<int8_t>(shift);
    ::aie::store_v(out + v * VEC, o);
  }
}

// ----------------------------------------------------------------- dispatch --
extern "C" void dwconv_1d_step(int8_t   *restrict win,
                               int16_t  *restrict w,
                               int8_t   *restrict out,
                               int32_t            shift,
                               int32_t            bias)
{
#ifdef DWCONV_SCALAR
  dwconv_1d_step_scalar(win, w, out, shift, bias);
#else
  dwconv_1d_step_vector(win, w, out, shift, bias);
#endif
}
