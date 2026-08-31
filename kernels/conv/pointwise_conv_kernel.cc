//===- pointwise_conv_kernel.cc ------------------------------------*- C++ -*-===//
//
// Pointwise (1x1) convolution for the parakeet conformer.
// Computes ONE output timestep per call: a dot product of the C_in-element
// input row with each column of the (C_in, C_out) weight matrix.
//
//   in [C_in]         int8     one input timestep; zero-point already
//                               subtracted on the host so we run signed.
//   w  [C_in, C_out]  int16    pointwise weights, C_in-major; zero-points
//                               subtracted host-side.  INT16 preserves the
//                               headroom needed for outlier weights.
//   out[C_out]        int8     one output row, saturated to int8.
//
// Layout details:
//   - Smoke-tier: C_in=64, C_out=64 so weights = 64*64*2 = 8 KB.
//   - Full parakeet: C_in=C_out=1024 would require 2 MB -- WAY over the
//     64 KB AIE2P tile DM limit.  A multi-pass or multi-tile tiling strategy
//     is needed for the full dims.  TODO: implement tiled GEMM pass.
//   - VEC = 64: int8 lanes per activation vector (AIE2P width).
//     After unpack to int16 we still have 64 lanes; AIE2P supports
//     int16 x int16 -> acc32 with mul_elem_64 (64-lane int16 vector).
//
// Tile DM budget (smoke-tier, C_in=C_out=64):
//   Input  ObjectFifo: (C_in=64) int8          =   64 B, depth=2 ->   128 B
//   Output ObjectFifo: (C_out=64) int8         =   64 B, depth=2 ->   128 B
//   Weight ObjectFifo: (C_in=64, C_out=64) int16 = 8192 B, depth=1 -> 8192 B
//   Total: ~8.5 KB -- well under the 64 KB AIE2P tile DM limit.
//
// Two implementations:
//   * pointwise_conv_step_scalar -- double loop, derisks layout end-to-end.
//   * pointwise_conv_step        -- vectorized: unpack int8 -> int16, then
//                                   int16 x int16 -> acc32.
// The Python wrapper imports `pointwise_conv_step`; flip the build-time
// POINTWISE_SCALAR define to fall back to the scalar version if the
// intrinsics path hits a Peano codegen issue.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

#include <aie_api/aie.hpp>

constexpr int VEC = 64;  // int8 lanes per activation vector

// ------------------------------------------------------------------ scalar --
static inline int8_t sat8(int32_t v) {
  if (v >  127) return  127;
  if (v < -128) return -128;
  return static_cast<int8_t>(v);
}

extern "C" void pointwise_conv_step_scalar(int8_t   *restrict in,   // (C_in,)        int8
                                           int16_t  *restrict w,    // (C_in, C_out)  int16, C_in-major
                                           int8_t   *restrict out,  // (C_out,)       int8
                                           int32_t            C_in,
                                           int32_t            C_out,
                                           int32_t            shift,
                                           int32_t            bias)
{
  for (int j = 0; j < C_out; ++j) {
    int32_t acc = 0;
    for (int i = 0; i < C_in; ++i) {
      // weights stored C_in-major: w[i, j] = w[i * C_out + j]
      acc += static_cast<int32_t>(in[i]) *
             static_cast<int32_t>(w[i * C_out + j]);
    }
    int32_t rounded = (acc + bias) >> shift;
    out[j] = sat8(rounded);
  }
}

#ifdef POINTWISE_VECTOR
// ------------------------------------------------------------------ vector --
// int8 activations x int16 weights -> acc32.
// Strategy: for each output element j, reduce across C_in using VEC=64
// lane vectors.  Load VEC int8 activations, unpack to int16, multiply with
// the matching VEC int16 weight slice for column j, accumulate into acc32.
// Repeat for C_in/VEC chunks, then horizontally reduce the acc32<VEC> to
// a scalar, apply bias+shift, saturate to int8.
extern "C" void pointwise_conv_step_vector(int8_t   *restrict in,
                                           int16_t  *restrict w,
                                           int8_t   *restrict out,
                                           int32_t            C_in,
                                           int32_t            C_out,
                                           int32_t            shift,
                                           int32_t            bias)
{
  ::aie::set_saturation(::aie::saturation_mode::saturate);
  ::aie::set_rounding(::aie::rounding_mode::symmetric_inf);

  const int vecs_per_col = C_in / VEC;  // number of VEC-wide chunks per C_in

  for (int j = 0; j < C_out; ++j) {
    // First chunk: mul (no accumulate into prior acc)
    ::aie::vector<int16_t, VEC> a0 = ::aie::unpack(::aie::load_v<VEC>(in));
    // w[i, j] for i in [0, VEC): stride C_out between rows, so gather.
    // We store weights C_in-major (row i = w + i*C_out), so column j chunk v
    // is not contiguous.  Load VEC consecutive i-values for fixed j by
    // reading w[0*C_out+j], w[1*C_out+j], ..., w[(VEC-1)*C_out+j].
    // Use scalar gather into a local buffer then load -- simplest correct path.
    int16_t w_col[VEC];
    for (int i = 0; i < VEC; ++i) w_col[i] = w[i * C_out + j];
    ::aie::vector<int16_t, VEC> b0 = ::aie::load_v<VEC>(w_col);
    ::aie::accum<acc32, VEC> acc = ::aie::mul(a0, b0);

    for (int v = 1; v < vecs_per_col; ++v) {
      ::aie::vector<int16_t, VEC> av = ::aie::unpack(::aie::load_v<VEC>(in + v * VEC));
      int16_t w_col_v[VEC];
      for (int i = 0; i < VEC; ++i) w_col_v[i] = w[(v * VEC + i) * C_out + j];
      ::aie::vector<int16_t, VEC> bv = ::aie::load_v<VEC>(w_col_v);
      acc = ::aie::mac(acc, av, bv);
    }

    // Horizontal reduce: sum all VEC lanes
    int32_t sum = ::aie::reduce_add(acc.to_vector<int32_t>());
    sum = (sum + bias) >> shift;
    out[j] = sat8(sum);
  }
}
#endif  // POINTWISE_VECTOR

// ----------------------------------------------------------------- dispatch --
extern "C" void pointwise_conv_step(int8_t   *restrict in,
                                    int16_t  *restrict w,
                                    int8_t   *restrict out,
                                    int32_t            C_in,
                                    int32_t            C_out,
                                    int32_t            shift,
                                    int32_t            bias)
{
#ifdef POINTWISE_VECTOR
  pointwise_conv_step_vector(in, w, out, C_in, C_out, shift, bias);
#else
  // Scalar is the default: Peano 21 crashes on the gather + reduce_add vector path.
  pointwise_conv_step_scalar(in, w, out, C_in, C_out, shift, bias);
#endif
}
