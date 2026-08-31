//===- layernorm_kernel.cc ------------------------------------------*- C++ -*-===//
//
// LayerNorm along the channel axis for the parakeet conformer.
// Computes ONE row (timestep) per call.
//
//   in [C]        int8        one row of activations
//   gamma [C]     float32     learned scale parameter
//   beta [C]      float32     learned shift parameter
//   out [C]       int8        normalized, scaled, shifted, requantized output
//   C_dim         int32       number of channels (expected 1024)
//
// Layout details:
//   - C = 1024 channels.
//   - VEC = 16: float32 lanes per vector for AIE2P.
//   - VECS_PER_ROW = C / VEC = 64 float32 vectors per row.
//
// Tile DM budget:
//   Input  ObjectFifo: (C=1024)     int8    =  1024 B, depth=2 ->  2048 B
//   Output ObjectFifo: (C=1024)     int8    =  1024 B, depth=2 ->  2048 B
//   Gamma  ObjectFifo: (C=1024)     float32 =  4096 B, depth=1 ->  4096 B
//   Beta   ObjectFifo: (C=1024)     float32 =  4096 B, depth=1 ->  4096 B
//   Total: ~12 KB -- well under the 64 KB AIE2P tile DM limit.
//
// Two implementations:
//   * layernorm_step_scalar  -- explicit loop, derisks layout end-to-end.
//   * layernorm_step_vector  -- vectorized reduction and normalize+scale+shift.
// The Python wrapper imports `layernorm_step`; flip the build-time
// LAYERNORM_SCALAR define to fall back to the scalar version if the
// intrinsics path hits a Peano codegen issue.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

#include <aie_api/aie.hpp>

constexpr int VEC_F32 = 16;     // float32 lanes per vector on AIE2P
constexpr int VEC_I8  = 64;     // int8 lanes per vector on AIE2P
constexpr int C_CONST = 1024;
constexpr int VECS_F32_PER_ROW = C_CONST / VEC_F32;  // 64
constexpr int VECS_I8_PER_ROW  = C_CONST / VEC_I8;   // 16

// ------------------------------------------------------------------ scalar --
static inline int8_t sat8(int32_t v) {
  if (v >  127) return  127;
  if (v < -128) return -128;
  return static_cast<int8_t>(v);
}

static inline float f_sqrt(float x) {
  // Simple Newton-Raphson sqrt for scalar path.
  if (x <= 0.0f) return 0.0f;
  float r = x;
  for (int i = 0; i < 8; ++i) {
    r = 0.5f * (r + x / r);
  }
  return r;
}

extern "C" void layernorm_step_scalar(int8_t   *restrict in,
                                      float    *restrict gb,   // gamma[C] || beta[C]
                                      int8_t   *restrict out,
                                      int32_t            C_dim)
{
  // Packed so we only need 2 tile DMA inputs (in + gb). A compute tile
  // has 2 inbound DMA channels; separate gamma/beta fifos would need 3.
  float *restrict gamma = gb;
  float *restrict beta = gb + C_dim;

  // Pass 1: compute mean
  float sum = 0.0f;
  for (int c = 0; c < C_dim; ++c) {
    sum += static_cast<float>(static_cast<int32_t>(in[c]));
  }
  float mean = sum / static_cast<float>(C_dim);

  // Pass 2: compute variance
  float var_sum = 0.0f;
  for (int c = 0; c < C_dim; ++c) {
    float diff = static_cast<float>(static_cast<int32_t>(in[c])) - mean;
    var_sum += diff * diff;
  }
  float var = var_sum / static_cast<float>(C_dim);
  float inv_std = 1.0f / f_sqrt(var + 1e-5f);

  // Pass 3: normalize, scale, shift, requantize
  for (int c = 0; c < C_dim; ++c) {
    float x_f = static_cast<float>(static_cast<int32_t>(in[c]));
    float x_norm = (x_f - mean) * inv_std;
    float y = x_norm * gamma[c] + beta[c];
    // Round to nearest, saturate to int8
    int32_t y_i32;
    if (y >= 0.0f) {
      y_i32 = static_cast<int32_t>(y + 0.5f);
    } else {
      y_i32 = static_cast<int32_t>(y - 0.5f);
    }
    out[c] = sat8(y_i32);
  }
}

#ifdef LAYERNORM_VECTOR
// ------------------------------------------------------------------ vector --
// Strategy:
//   Pass 1: load int8 -> convert to float32 -> reduce_add for sum -> mean
//   Pass 2: load int8 -> convert to float32 -> subtract mean -> square -> reduce_add for var
//   Pass 3: load int8 -> convert to float32 -> normalize -> mul gamma -> add beta -> saturate to int8
//
// int8 -> float32 conversion: load VEC_I8=64 int8, unpack to int16, then
// process in groups of VEC_F32=16 by casting int16 -> int32 -> float.
extern "C" void layernorm_step_vector(int8_t   *restrict in,
                                      float    *restrict gamma,
                                      float    *restrict beta,
                                      int8_t   *restrict out,
                                      int32_t            C_dim)
{
  ::aie::set_saturation(::aie::saturation_mode::saturate);
  ::aie::set_rounding(::aie::rounding_mode::symmetric_inf);

  // --- Pass 1: compute sum for mean ---
  float total_sum = 0.0f;
  for (int v = 0; v < VECS_I8_PER_ROW; ++v) {
    ::aie::vector<int8_t, VEC_I8> a = ::aie::load_v<VEC_I8>(in + v * VEC_I8);
    ::aie::vector<int16_t, VEC_I8> a16 = ::aie::unpack(a);
    // Process 4 sub-vectors of VEC_F32=16 float32 each
    for (int s = 0; s < 4; ++s) {
      ::aie::vector<int16_t, VEC_F32> sub = a16.extract<VEC_F32>(s);
      ::aie::vector<int32_t, VEC_F32> i32 = ::aie::pack(::aie::unpack(sub));
      ::aie::vector<float, VEC_F32> f32 = ::aie::to_float(i32);
      total_sum += ::aie::reduce_add(f32);
    }
  }
  float mean = total_sum / static_cast<float>(C_dim);

  // --- Pass 2: compute variance ---
  ::aie::vector<float, VEC_F32> v_mean = ::aie::broadcast<float, VEC_F32>(mean);
  float var_sum = 0.0f;
  for (int v = 0; v < VECS_I8_PER_ROW; ++v) {
    ::aie::vector<int8_t, VEC_I8> a = ::aie::load_v<VEC_I8>(in + v * VEC_I8);
    ::aie::vector<int16_t, VEC_I8> a16 = ::aie::unpack(a);
    for (int s = 0; s < 4; ++s) {
      ::aie::vector<int16_t, VEC_F32> sub = a16.extract<VEC_F32>(s);
      ::aie::vector<int32_t, VEC_F32> i32 = ::aie::pack(::aie::unpack(sub));
      ::aie::vector<float, VEC_F32> f32 = ::aie::to_float(i32);
      ::aie::vector<float, VEC_F32> diff = ::aie::sub(f32, v_mean);
      ::aie::vector<float, VEC_F32> diff_sq = ::aie::mul(diff, diff);
      var_sum += ::aie::reduce_add(diff_sq);
    }
  }
  float var = var_sum / static_cast<float>(C_dim);
  float inv_std = ::aie::invsqrt(var + 1e-5f);
  ::aie::vector<float, VEC_F32> v_inv_std = ::aie::broadcast<float, VEC_F32>(inv_std);

  // --- Pass 3: normalize, scale, shift, requantize ---
  for (int v = 0; v < VECS_I8_PER_ROW; ++v) {
    ::aie::vector<int8_t, VEC_I8> a = ::aie::load_v<VEC_I8>(in + v * VEC_I8);
    ::aie::vector<int16_t, VEC_I8> a16 = ::aie::unpack(a);
    ::aie::vector<int8_t, VEC_I8> result;

    for (int s = 0; s < 4; ++s) {
      ::aie::vector<int16_t, VEC_F32> sub = a16.extract<VEC_F32>(s);
      ::aie::vector<int32_t, VEC_F32> i32 = ::aie::pack(::aie::unpack(sub));
      ::aie::vector<float, VEC_F32> f32 = ::aie::to_float(i32);

      // x_norm = (x - mean) * inv_std
      ::aie::vector<float, VEC_F32> diff = ::aie::sub(f32, v_mean);
      ::aie::vector<float, VEC_F32> x_norm = ::aie::mul(diff, v_inv_std);

      // y = x_norm * gamma + beta
      ::aie::vector<float, VEC_F32> g = ::aie::load_v<VEC_F32>(gamma + v * VEC_I8 + s * VEC_F32);
      ::aie::vector<float, VEC_F32> b = ::aie::load_v<VEC_F32>(beta  + v * VEC_I8 + s * VEC_F32);
      ::aie::vector<float, VEC_F32> y = ::aie::add(::aie::mul(x_norm, g), b);

      // Requantize: float -> int32 -> int8 (with saturation)
      ::aie::vector<int32_t, VEC_F32> y_i32 = ::aie::to_fixed<int32_t>(y);
      // Pack int32 -> int16 -> int8 for this sub-vector
      ::aie::vector<int16_t, VEC_F32> y_i16 = ::aie::pack(y_i32);
      ::aie::vector<int8_t, VEC_F32> y_i8 = ::aie::pack(y_i16);
      result.insert(s, y_i8);
    }

    ::aie::store_v(out + v * VEC_I8, result);
  }
}
#endif  // LAYERNORM_VECTOR

// ----------------------------------------------------------------- dispatch --
extern "C" void layernorm_step(int8_t   *restrict in,
                               float    *restrict gb,
                               int8_t   *restrict out,
                               int32_t            C_dim)
{
#ifdef LAYERNORM_VECTOR
  layernorm_step_vector(in, gb, gb + C_dim, out, C_dim);
#else
  // Scalar is the default: Peano cannot compile aie::to_fixed<int32_t> on float16-lane acc.
  layernorm_step_scalar(in, gb, out, C_dim);
#endif
}
