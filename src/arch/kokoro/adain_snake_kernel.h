#pragma once

// AdaIN followed by Snake1D, for the CPU backend.
//
// The generator applies this pair 24 times to tensors of several MiB. As ggml
// ops it is seven passes over memory (norm, two muls, three adds, snake); here
// each channel is read twice and written once.

#include <cmath>
#include <cstdint>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace kokopop {
namespace adain_snake_kernel {

struct Channel {
    float norm_w, norm_b;  ///< learned affine of the instance norm
    float gamma, beta;     ///< style projection
    float alpha;           ///< snake frequency
};

/// The affine map from a raw sample to the snake's input.
struct Affine {
    float mean, scale, shift;
};

/// Instance norm (eps 1e-5), learned affine and style modulation, folded.
inline Affine fold(const float * x, int64_t n, const Channel & c) {
    // Lane-wise float sums over short blocks, accumulated in double: vectorises
    // without letting the error grow with the length of the chunk.
    constexpr int64_t BLOCK = 256, LANES = 16;
    const auto reduce = [&](auto && term) {
        double total = 0.0;
        int64_t i = 0;
        for (; i + BLOCK <= n; i += BLOCK) {
            float lanes[LANES] = {};
            for (int64_t j = 0; j < BLOCK; j += LANES) {
                for (int64_t l = 0; l < LANES; ++l) lanes[l] += term(x[i + j + l]);
            }
            for (const float v : lanes) total += v;
        }
        for (; i < n; ++i) total += term(x[i]);
        return total / static_cast<double>(n);
    };
    const float mean = static_cast<float>(reduce([](float v) { return v; }));
    const float var = static_cast<float>(reduce([mean](float v) { return (v - mean) * (v - mean); }));
    const float gain = 1.0f + c.gamma;
    return {mean, c.norm_w * gain / std::sqrt(var + 1e-5f), c.norm_b * gain + c.beta};
}

/// y = v + sin^2(alpha * v) / alpha, with v = (x - mean) * scale + shift
inline void snake_scalar(float * y, const float * x, int64_t n, const Affine & a, float alpha) {
    const float inv_alpha = 1.0f / alpha;
    for (int64_t i = 0; i < n; ++i) {
        const float v = (x[i] - a.mean) * a.scale + a.shift;
        const float s = std::sin(alpha * v);
        y[i] = v + s * s * inv_alpha;
    }
}

// sin^2 has period pi, so the argument is reduced to r in [-pi/2, pi/2] without
// tracking the sign, and sin(r) taken from its series up to r^11, whose first
// dropped term is below 6e-8 there.
constexpr float INV_PI = 0.318309886183790672f;
constexpr float PI_HI  = 3.14159274101257324f;       // float(pi)
constexpr float PI_LO  = -8.74227765734758577e-08f;  // pi - float(pi)
constexpr float S3  = -1.66666666666666667e-01f;
constexpr float S5  =  8.33333333333333333e-03f;
constexpr float S7  = -1.98412698412698413e-04f;
constexpr float S9  =  2.75573192239858907e-06f;
constexpr float S11 = -2.50521083854417188e-08f;

inline void snake(float * y, const float * x, int64_t n, const Affine & a, float alpha) {
    int64_t i = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float32x4_t mean = vdupq_n_f32(a.mean);
    const float32x4_t shift = vdupq_n_f32(a.shift);
    const float32x4_t inv_alpha = vdupq_n_f32(1.0f / alpha);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vfmaq_n_f32(shift, vsubq_f32(vld1q_f32(x + i), mean), a.scale);
        const float32x4_t arg = vmulq_n_f32(v, alpha);
        const float32x4_t k = vrndnq_f32(vmulq_n_f32(arg, INV_PI));
        const float32x4_t r = vfmsq_n_f32(vfmsq_n_f32(arg, k, PI_HI), k, PI_LO);
        const float32x4_t r2 = vmulq_f32(r, r);
        float32x4_t p = vfmaq_n_f32(vdupq_n_f32(S9), r2, S11);
        p = vfmaq_f32(vdupq_n_f32(S7), p, r2);
        p = vfmaq_f32(vdupq_n_f32(S5), p, r2);
        p = vfmaq_f32(vdupq_n_f32(S3), p, r2);
        const float32x4_t s = vfmaq_f32(r, vmulq_f32(r, r2), p);
        vst1q_f32(y + i, vfmaq_f32(v, vmulq_f32(s, s), inv_alpha));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 mean = _mm256_set1_ps(a.mean);
    const __m256 scale = _mm256_set1_ps(a.scale);
    const __m256 shift = _mm256_set1_ps(a.shift);
    const __m256 valpha = _mm256_set1_ps(alpha);
    const __m256 inv_alpha = _mm256_set1_ps(1.0f / alpha);
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), mean), scale, shift);
        const __m256 arg = _mm256_mul_ps(v, valpha);
        const __m256 k = _mm256_round_ps(_mm256_mul_ps(arg, _mm256_set1_ps(INV_PI)),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(PI_LO),
                                          _mm256_fnmadd_ps(k, _mm256_set1_ps(PI_HI), arg));
        const __m256 r2 = _mm256_mul_ps(r, r);
        __m256 p = _mm256_fmadd_ps(r2, _mm256_set1_ps(S11), _mm256_set1_ps(S9));
        p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(S7));
        p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(S5));
        p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(S3));
        const __m256 s = _mm256_fmadd_ps(_mm256_mul_ps(r, r2), p, r);
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(_mm256_mul_ps(s, s), inv_alpha, v));
    }
#endif
    snake_scalar(y + i, x + i, n - i, a, alpha);
}

inline void run_channel(float * y, const float * x, int64_t n, const Channel & c) {
    snake(y, x, n, fold(x, n, c), c.alpha);
}

} // namespace adain_snake_kernel
} // namespace kokopop
