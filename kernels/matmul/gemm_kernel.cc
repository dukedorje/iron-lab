//===- gemm_kernel.cc -----------------------------------------------*- C++ -*-===//
//
// General INT8 matrix multiply (GEMM) tile kernel for AIE2P.
// Computes one tile of the output matrix C = A * B per call.
//
//   a[M_tile, K_dim]   int8    input rows (streamed per tile)
//   b[K_dim, N_tile]   int8    weight matrix (stationary on tile)
//   c[M_tile, N_tile]  int8    output tile, saturated to int8
//
// Two implementations:
//   * gemm_tile_step_scalar  -- triple loop, derisks layout end-to-end.
//   * gemm_tile_step_vector  -- vectorized: int8 x int8 dot product via
//                               aie::mul/aie::mac with acc32 accumulation.
// The Python wrapper imports `gemm_tile_step`; flip the build-time
// GEMM_SCALAR define to fall back to the scalar version if the
// intrinsics path hits a Peano codegen issue.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

#include <aie_api/aie.hpp>

constexpr int VEC = 64;  // int8 lanes per vector for AIE2P

// ------------------------------------------------------------------ scalar --
static inline int8_t sat8(int32_t v) {
  if (v >  127) return  127;
  if (v < -128) return -128;
  return static_cast<int8_t>(v);
}

extern "C" void gemm_tile_step_scalar(int8_t  *restrict a,      // (M_tile, K_dim) int8
                                      int8_t  *restrict b,      // (K_dim, N_tile) int8
                                      int8_t  *restrict c,      // (M_tile, N_tile) int8
                                      int32_t           M_tile,
                                      int32_t           N_tile,
                                      int32_t           K_dim,
                                      int32_t           shift,
                                      int32_t           bias)
{
  for (int m = 0; m < M_tile; ++m) {
    for (int n = 0; n < N_tile; ++n) {
      int32_t acc = 0;
      for (int k = 0; k < K_dim; ++k) {
        acc += static_cast<int32_t>(a[m * K_dim + k]) *
               static_cast<int32_t>(b[k * N_tile + n]);
      }
      int32_t rounded = (acc + bias) >> shift;
      c[m * N_tile + n] = sat8(rounded);
    }
  }
}

// ------------------------------------------------------------------ vector --
// Strategy: for each output row m, iterate over N in chunks of VEC.
// For each chunk, accumulate K dot products: load VEC int8 elements from
// row k of B, multiply with broadcast of a[m,k], accumulate in acc32.
// This is an outer-product style vectorisation over the N dimension.
extern "C" void gemm_tile_step_vector(int8_t  *restrict a,
                                      int8_t  *restrict b,
                                      int8_t  *restrict c,
                                      int32_t           M_tile,
                                      int32_t           N_tile,
                                      int32_t           K_dim,
                                      int32_t           shift,
                                      int32_t           bias)
{
  ::aie::set_saturation(::aie::saturation_mode::saturate);
  ::aie::set_rounding(::aie::rounding_mode::symmetric_inf);

  int vecs_per_row = N_tile / VEC;

  for (int m = 0; m < M_tile; ++m) {
    int8_t *restrict ap = a + m * K_dim;

    for (int v = 0; v < vecs_per_row; ++v) {
      ::aie::accum<acc32, VEC> acc;
      acc.from_vector(::aie::broadcast<int32_t, VEC>(bias));

      // k=0: mul
      {
        ::aie::vector<int8_t, VEC> bv = ::aie::load_v<VEC>(b + 0 * N_tile + v * VEC);
        ::aie::vector<int8_t, VEC> av = ::aie::broadcast<int8_t, VEC>(ap[0]);
        acc = ::aie::mac(acc, av, bv);
      }

      // k=1..K-1: mac
      for (int k = 1; k < K_dim; ++k) {
        ::aie::vector<int8_t, VEC> bv = ::aie::load_v<VEC>(b + k * N_tile + v * VEC);
        ::aie::vector<int8_t, VEC> av = ::aie::broadcast<int8_t, VEC>(ap[k]);
        acc = ::aie::mac(acc, av, bv);
      }

      ::aie::vector<int8_t, VEC> o = acc.to_vector<int8_t>(shift);
      ::aie::store_v(c + m * N_tile + v * VEC, o);
    }
  }
}

// ----------------------------------------------------------------- dispatch --
extern "C" void gemm_tile_step(int8_t  *restrict a,
                               int8_t  *restrict b,
                               int8_t  *restrict c,
                               int32_t           M_tile,
                               int32_t           N_tile,
                               int32_t           K_dim,
                               int32_t           shift,
                               int32_t           bias)
{
#ifdef GEMM_SCALAR
  gemm_tile_step_scalar(a, b, c, M_tile, N_tile, K_dim, shift, bias);
#else
  gemm_tile_step_vector(a, b, c, M_tile, N_tile, K_dim, shift, bias);
#endif
}
