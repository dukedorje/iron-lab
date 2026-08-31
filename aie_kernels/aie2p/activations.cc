//===- activations_kernel.cc ----------------------------------------*- C++ -*-===//
//
// Element-wise activation kernels for the parakeet conformer on AIE2P.
//
//   in [C]   int8    one row of C channels, zero-points pre-subtracted by host
//   out[C]   int8    one row of C channels, requantized to int8
//
// Layout details:
//   - C = 1024 channels.
//   - VEC = 64: int8 lanes per vector.
//   - One call processes one complete row (one timestep).
//   - Tile DM cost: 2 * C = 2048 bytes for input+output buffers (trivial).
//
// Two implementations per activation:
//   * _scalar  -- scalar float loop, derisks layout end-to-end.
//   * dispatch -- vectorized path (TODO: LUT-based int8 vector impl).
//
// Build-time dispatch:
//   - ACTIVATION_SCALAR defined -> scalar path (default for initial impl).
//   - Unset -> scalar path still used until vector impl is written.
//
// Requantization:
//   out[c] = clip(round(act(x_f) / out_scale), -128, 127)
//   where x_f = float(in[c] - in_zp)
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

#include <aie_api/aie.hpp>

constexpr int C_CHANNELS = 1024;

// Peano's AIE2P libc++ has no float libm (expf/tanhf/roundf). Scalar
// approximations live here so the smoke kernels compile.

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

static inline float aie_tanh(float x) {
    float e = aie_exp(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

static inline int32_t aie_round_i32(float x) {
    return (int32_t)(x >= 0.0f ? x + 0.5f : x - 0.5f);
}

// ------------------------------------------------------------------ helpers --

static inline int8_t sat8(int32_t v) {
    if (v >  127) return  127;
    if (v < -128) return -128;
    return static_cast<int8_t>(v);
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + aie_exp(-x));
}

// -------------------------------------------------------------------- SiLU --

static void silu_step_scalar(const int8_t* __restrict__ in,
                             int8_t*       __restrict__ out,
                             int32_t                    C_dim,
                             int32_t                    in_zp,
                             float                      out_scale)
{
    for (int c = 0; c < C_dim; ++c) {
        float x_f = static_cast<float>(static_cast<int32_t>(in[c]) - in_zp);
        float y_f = x_f * sigmoid_f(x_f);
        out[c] = sat8(aie_round_i32(y_f / out_scale));
    }
}

// TODO: vector implementation using LUT for sigmoid approximation.
//   Strategy:
//     1. Build a 256-entry LUT: lut[i] = sigmoid(float(i) - 128) * 128, stored as int8.
//     2. Use aie::lut (table lookup intrinsic) for vectorized sigmoid.
//     3. Multiply in[c] * lut_sigmoid[in[c] + 128] -> int16 product.
//     4. Requantize to int8.

extern "C" void silu_step(int8_t*  __restrict__ in,
                          int8_t*  __restrict__ out,
                          int32_t               C_dim,
                          int32_t               in_zp,
                          float                 out_scale)
{
    silu_step_scalar(in, out, C_dim, in_zp, out_scale);
}

// -------------------------------------------------------------------- GeLU --

// GeLU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// This is the same approximation used by PyTorch / Hugging Face "gelu_new".
static constexpr float GELU_COEFF  = 0.044715f;
static constexpr float GELU_FACTOR = 0.7978845608028654f;  // sqrt(2 / pi)

static void gelu_step_scalar(const int8_t* __restrict__ in,
                             int8_t*       __restrict__ out,
                             int32_t                    C_dim,
                             int32_t                    in_zp,
                             float                      out_scale)
{
    for (int c = 0; c < C_dim; ++c) {
        float x = static_cast<float>(static_cast<int32_t>(in[c]) - in_zp);
        float inner = GELU_FACTOR * (x + GELU_COEFF * x * x * x);
        float y_f = 0.5f * x * (1.0f + aie_tanh(inner));
        out[c] = sat8(aie_round_i32(y_f / out_scale));
    }
}

// TODO: vector implementation.
//   Strategy: exact erf path using polynomial approximation on float vectors,
//   or pre-computed LUT on the dequantized int8 domain (256 entries).

extern "C" void gelu_step(int8_t*  __restrict__ in,
                          int8_t*  __restrict__ out,
                          int32_t               C_dim,
                          int32_t               in_zp,
                          float                 out_scale)
{
    gelu_step_scalar(in, out, C_dim, in_zp, out_scale);
}
