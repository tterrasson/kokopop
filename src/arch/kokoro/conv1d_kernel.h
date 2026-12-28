#pragma once

// Stride-1 dilated conv1d for the CPU backend.
//
// ggml's path materialises im2col, rounds it to f16 and takes one dot product
// per output value. This one reads the input in place and computes tiles of
// 4 output channels x 16 samples: one weight group load serves 64
// multiply-adds, in f32 throughout.
//
// Only built where a vector tile exists. Elsewhere ggml, which is compiled for
// the host's instruction set even when kokopop is not, stays the faster choice.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <ggml.h>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define KOKOPOP_HAS_CONV1D_KERNEL 1
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define KOKOPOP_HAS_CONV1D_KERNEL 1
#endif

namespace kokopop {
namespace conv1d_kernel {

constexpr int64_t TILE_T  = 16;
constexpr int64_t TILE_OC = 4;

/// Samples covered by one unit of work. Every channel group sweeps a time block
/// before the next block starts, so the slice of input they share stays in L2.
constexpr int64_t BLOCK_T = 32 * TILE_T;

struct Shape {
    int64_t il;        ///< input length
    int64_t ic;        ///< input channels
    int64_t ol;        ///< output length
    int64_t oc;        ///< output channels
    int64_t k;         ///< taps
    int64_t dilation;
    int64_t padding;   ///< zeros on the left
};

/// Userdata of one graph node. A graph is built for a single compute, so the
/// work counter never needs a reset.
struct Params {
    Shape shape;
    std::atomic<int64_t> next{0};
    explicit Params(const Shape & s) : shape(s) {}
};

/// acc[o][t] = sum_ic sum_k w[ic][k][o] * x[ic * stride + k * dilation + t]
/// for one tile. `w` is interleaved by packed_group().
inline void tile_scalar(float * acc, const float * w, const float * x, int64_t stride,
                        int64_t ic, int64_t k, int64_t dilation) {
    std::fill_n(acc, TILE_OC * TILE_T, 0.0f);
    for (int64_t c = 0; c < ic; ++c, x += stride) {
        for (int64_t j = 0; j < k; ++j, w += TILE_OC) {
            for (int64_t o = 0; o < TILE_OC; ++o) {
                for (int64_t t = 0; t < TILE_T; ++t) {
                    acc[o * TILE_T + t] += w[o] * x[j * dilation + t];
                }
            }
        }
    }
}

#if defined(__ARM_NEON) && defined(__aarch64__)

inline void tile(float * acc, const float * w, const float * x, int64_t stride,
                 int64_t ic, int64_t k, int64_t dilation) {
    float32x4_t a[TILE_OC][4];
    for (auto & row : a) for (auto & v : row) v = vdupq_n_f32(0.0f);
    for (int64_t c = 0; c < ic; ++c, x += stride) {
        const float * xk = x;
        for (int64_t j = 0; j < k; ++j, w += TILE_OC, xk += dilation) {
            const float32x4_t vw = vld1q_f32(w);
            const float32x4_t x0 = vld1q_f32(xk);
            const float32x4_t x1 = vld1q_f32(xk + 4);
            const float32x4_t x2 = vld1q_f32(xk + 8);
            const float32x4_t x3 = vld1q_f32(xk + 12);
#define KOKOPOP_CONV1D_ROW(o)                             \
            a[o][0] = vfmaq_laneq_f32(a[o][0], x0, vw, o); \
            a[o][1] = vfmaq_laneq_f32(a[o][1], x1, vw, o); \
            a[o][2] = vfmaq_laneq_f32(a[o][2], x2, vw, o); \
            a[o][3] = vfmaq_laneq_f32(a[o][3], x3, vw, o)
            KOKOPOP_CONV1D_ROW(0);
            KOKOPOP_CONV1D_ROW(1);
            KOKOPOP_CONV1D_ROW(2);
            KOKOPOP_CONV1D_ROW(3);
#undef KOKOPOP_CONV1D_ROW
        }
    }
    for (int64_t o = 0; o < TILE_OC; ++o) {
        for (int64_t v = 0; v < 4; ++v) vst1q_f32(acc + o * TILE_T + 4 * v, a[o][v]);
    }
}

#elif defined(__AVX2__) && defined(__FMA__)

inline void tile(float * acc, const float * w, const float * x, int64_t stride,
                 int64_t ic, int64_t k, int64_t dilation) {
    __m256 a[TILE_OC][2];
    for (auto & row : a) for (auto & v : row) v = _mm256_setzero_ps();
    for (int64_t c = 0; c < ic; ++c, x += stride) {
        const float * xk = x;
        for (int64_t j = 0; j < k; ++j, w += TILE_OC, xk += dilation) {
            const __m256 x0 = _mm256_loadu_ps(xk);
            const __m256 x1 = _mm256_loadu_ps(xk + 8);
#define KOKOPOP_CONV1D_ROW(o)                                                       \
            {                                                                       \
                const __m256 vw = _mm256_broadcast_ss(w + o);                       \
                a[o][0] = _mm256_fmadd_ps(vw, x0, a[o][0]);                         \
                a[o][1] = _mm256_fmadd_ps(vw, x1, a[o][1]);                         \
            }
            KOKOPOP_CONV1D_ROW(0)
            KOKOPOP_CONV1D_ROW(1)
            KOKOPOP_CONV1D_ROW(2)
            KOKOPOP_CONV1D_ROW(3)
#undef KOKOPOP_CONV1D_ROW
        }
    }
    for (int64_t o = 0; o < TILE_OC; ++o) {
        _mm256_storeu_ps(acc + o * TILE_T, a[o][0]);
        _mm256_storeu_ps(acc + o * TILE_T + 8, a[o][1]);
    }
}

#else

inline void tile(float * acc, const float * w, const float * x, int64_t stride,
                 int64_t ic, int64_t k, int64_t dilation) {
    tile_scalar(acc, w, x, stride, ic, k, dilation);
}

#endif

/// Interleaves the weights of output channels [oc0, oc0 + 4) as [ic][k][o].
/// `weight` holds [K, IC, OC], fastest first; channels past OC read as zero.
inline void packed_group(const void * weight, ggml_type type, const Shape & s,
                         int64_t oc0, std::vector<float> & out) {
    const int64_t n = s.ic * s.k;
#if defined(__ARM_NEON) && defined(__aarch64__)
    if (type == GGML_TYPE_F16 && oc0 + TILE_OC <= s.oc) {
        out.resize(static_cast<size_t>(n * TILE_OC));
        const uint16_t * r0 = static_cast<const uint16_t *>(weight) + oc0 * n;
        const uint16_t * r1 = r0 + n;
        const uint16_t * r2 = r1 + n;
        const uint16_t * r3 = r2 + n;
        const auto widen = [](const uint16_t * p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); };
        int64_t i = 0;
        for (; i + 4 <= n; i += 4) {
            vst4q_f32(out.data() + i * TILE_OC, (float32x4x4_t{{widen(r0 + i), widen(r1 + i), widen(r2 + i), widen(r3 + i)}}));
        }
        for (; i < n; ++i) {
            float * dst = out.data() + i * TILE_OC;
            dst[0] = ggml_fp16_to_fp32(r0[i]);
            dst[1] = ggml_fp16_to_fp32(r1[i]);
            dst[2] = ggml_fp16_to_fp32(r2[i]);
            dst[3] = ggml_fp16_to_fp32(r3[i]);
        }
        return;
    }
#endif
    out.assign(static_cast<size_t>(n * TILE_OC), 0.0f);
    for (int64_t o = 0; o < std::min(TILE_OC, s.oc - oc0); ++o) {
        const int64_t row = (oc0 + o) * n;
        if (type == GGML_TYPE_F16) {
            const ggml_fp16_t * src = static_cast<const ggml_fp16_t *>(weight) + row;
            for (int64_t i = 0; i < n; ++i) {
                out[static_cast<size_t>(i * TILE_OC + o)] = ggml_fp16_to_fp32(src[i]);
            }
        } else {
            const float * src = static_cast<const float *>(weight) + row;
            for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i * TILE_OC + o)] = src[i];
        }
    }
}

/// y = conv1d(x, weight) + bias, where `bias` holds OC values or is null. x is [IL, IC] and y is [OL, OC], time
/// fastest. Any number of threads may run this on the same arguments: each
/// takes the next (time block, channel group) from `next`, which starts at 0,
/// so a thread the system slows down does not hold the others up.
inline void run(const Shape & s, const float * x, const void * weight, ggml_type type,
                const float * bias, float * y, std::atomic<int64_t> & next) {
    const int64_t groups = (s.oc + TILE_OC - 1) / TILE_OC;
    const int64_t units  = (s.ol + BLOCK_T - 1) / BLOCK_T * groups;
    const int64_t span   = (s.k - 1) * s.dilation + TILE_T;

    static thread_local std::vector<float> packed;
    static thread_local std::vector<float> edge;
    alignas(32) float acc[TILE_OC * TILE_T];

    for (int64_t u = next.fetch_add(1, std::memory_order_relaxed); u < units;
         u = next.fetch_add(1, std::memory_order_relaxed)) {
        const int64_t t_block = u / groups * BLOCK_T;
        const int64_t t_end   = std::min(t_block + BLOCK_T, s.ol);
        const int64_t oc0     = u % groups * TILE_OC;
        packed_group(weight, type, s, oc0, packed);
        for (int64_t t0 = t_block; t0 < t_end; t0 += TILE_T) {
            const int64_t src = t0 - s.padding;
            if (src >= 0 && src + span <= s.il) {
                tile(acc, packed.data(), x + src, s.il, s.ic, s.k, s.dilation);
            } else {
                // The tile reads past either end: give it a zero-padded copy.
                edge.assign(static_cast<size_t>(span * s.ic), 0.0f);
                const int64_t from = std::max<int64_t>(src, 0);
                const int64_t to   = std::min(src + span, s.il);
                for (int64_t c = 0; c < s.ic && from < to; ++c) {
                    std::copy(x + c * s.il + from, x + c * s.il + to,
                              edge.data() + c * span + (from - src));
                }
                tile(acc, packed.data(), edge.data(), span, s.ic, s.k, s.dilation);
            }
            const int64_t n = std::min(TILE_T, t_end - t0);
            for (int64_t o = 0; o < std::min(TILE_OC, s.oc - oc0); ++o) {
                const float b = bias != nullptr ? bias[oc0 + o] : 0.0f;
                const float * src_row = acc + o * TILE_T;
                float * dst_row = y + (oc0 + o) * s.ol + t0;
                for (int64_t t = 0; t < n; ++t) dst_row[t] = src_row[t] + b;
            }
        }
    }
}

} // namespace conv1d_kernel
} // namespace kokopop
