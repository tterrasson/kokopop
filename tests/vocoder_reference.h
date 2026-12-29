#pragma once

// What the vocoder kernels compute, stated in double precision, and the seeded
// data to feed them. Shared by the Metal and CPU kernel tests.

#include "test_helpers.h"

#include <ggml.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace vocoder_reference {

/// Deterministic values in [-scale, scale], different for every seed.
struct Pattern {
    uint32_t state;
    explicit Pattern(uint32_t seed) : state(seed * 2654435761u + 1u) {}
    float next(float scale) {
        state = state * 1664525u + 1013904223u;
        return scale * (static_cast<float>(state >> 8) / 8388608.0f - 1.0f);
    }
};

inline std::vector<float> patterned(size_t n, uint32_t seed, float scale = 1.0f) {
    Pattern p(seed);
    std::vector<float> v(n);
    for (float & x : v) x = p.next(scale);
    return v;
}

/// Owns the weight tensors of one test.
struct Weights {
    ggml_context * ctx;
    uint32_t seed = 1;
    Weights() : ctx(ggml_init({64u * 1024u * 1024u, nullptr, false})) {}
    ~Weights() { ggml_free(ctx); }
    Weights(const Weights &) = delete;
    Weights & operator=(const Weights &) = delete;

    ggml_tensor * make(ggml_type type, int64_t n0, int64_t n1, int64_t n2, float scale, float offset = 0.0f) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, type, n0, n1, n2);
        Pattern p(seed++);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            const float v = offset + p.next(scale);
            if (type == GGML_TYPE_F16) static_cast<ggml_fp16_t *>(t->data)[i] = ggml_fp32_to_fp16(v);
            else static_cast<float *>(t->data)[i] = v;
        }
        return t;
    }
    ggml_tensor * vec(int64_t n, float scale, float offset = 0.0f) {
        return make(GGML_TYPE_F32, n, 1, 1, scale, offset);
    }
};

inline double value(const ggml_tensor * t, int64_t i) {
    return t->type == GGML_TYPE_F16
        ? ggml_fp16_to_fp32(static_cast<const ggml_fp16_t *>(t->data)[i])
        : static_cast<const float *>(t->data)[i];
}

using Signal = std::vector<double>;  // [T, C], T fastest

inline Signal ref_conv1d(const Signal & x, int64_t il, int64_t ic_n, const ggml_tensor * w, const ggml_tensor * b,
                  int k_n, int stride, int dilation, int padding) {
    const int64_t oc_n = b->ne[0];
    const int64_t ol = (il + int64_t{2} * padding - static_cast<int64_t>(dilation) * (k_n - 1) - 1) / stride + 1;
    Signal y(static_cast<size_t>(ol * oc_n));
    for (int64_t oc = 0; oc < oc_n; ++oc) {
        for (int64_t t = 0; t < ol; ++t) {
            double acc = value(b, oc);
            for (int64_t ic = 0; ic < ic_n; ++ic) {
                for (int64_t k = 0; k < k_n; ++k) {
                    const int64_t src = t * stride - padding + k * dilation;
                    if (src < 0 || src >= il) continue;
                    acc += value(w, k + k_n * (ic + ic_n * oc)) * x[static_cast<size_t>(src + il * ic)];
                }
            }
            y[static_cast<size_t>(t + ol * oc)] = acc;
        }
    }
    return y;
}

inline Signal ref_convt(const Signal & x, int64_t il, const ggml_tensor * w, const ggml_tensor * b,
                 int stride, int crop, int64_t ol) {
    const int64_t k_n = w->ne[0], oc_n = w->ne[1], ic_n = w->ne[2];
    Signal y(static_cast<size_t>(ol * oc_n));
    for (int64_t oc = 0; oc < oc_n; ++oc) {
        for (int64_t t = 0; t < ol; ++t) y[static_cast<size_t>(t + ol * oc)] = value(b, oc);
        for (int64_t ic = 0; ic < ic_n; ++ic) {
            for (int64_t ti = 0; ti < il; ++ti) {
                for (int64_t k = 0; k < k_n; ++k) {
                    const int64_t t = ti * stride + k - crop;
                    if (t < 0 || t >= ol) continue;
                    y[static_cast<size_t>(t + ol * oc)] +=
                        value(w, k + k_n * (oc + oc_n * ic)) * x[static_cast<size_t>(ti + il * ic)];
                }
            }
        }
    }
    return y;
}

inline Signal ref_adain_snake(const Signal & x, int64_t t_n, int64_t c_n, const ggml_tensor * nw, const ggml_tensor * nb,
                       const float * gamma, const float * beta, const ggml_tensor * alpha) {
    Signal y(x.size());
    for (int64_t c = 0; c < c_n; ++c) {
        const double * xc = x.data() + c * t_n;
        double mean = 0.0, var = 0.0;
        for (int64_t t = 0; t < t_n; ++t) mean += xc[t];
        mean /= static_cast<double>(t_n);
        for (int64_t t = 0; t < t_n; ++t) var += (xc[t] - mean) * (xc[t] - mean);
        var /= static_cast<double>(t_n);
        const double a = value(alpha, c);
        for (int64_t t = 0; t < t_n; ++t) {
            double v = (xc[t] - mean) / std::sqrt(var + 1e-5) * value(nw, c) + value(nb, c);
            v = v * (1.0 + gamma[c]) + beta[c];
            const double s = std::sin(a * v);
            y[static_cast<size_t>(t + c * t_n)] = v + s * s / a;
        }
    }
    return y;
}

inline Signal widen(const std::vector<float> & v) { return Signal(v.begin(), v.end()); }

inline void check_close(const std::vector<float> & got, const Signal & want, double tolerance) {
    REQUIRE_EQ(got.size(), want.size());
    double worst = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        double e = std::fabs(static_cast<double>(got[i]) - want[i]);
        if (std::isnan(e)) e = std::numeric_limits<double>::infinity();
        if (e > worst) { worst = e; at = i; }
    }
    CAPTURE(at);
    CHECK_LE(worst, tolerance);
}

} // namespace vocoder_reference
