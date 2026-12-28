#include "test_helpers.h"
#include "vocoder_reference.h"

#ifdef KOKOPOP_HAS_METAL

#include "backend/metal_vocoder.h"
#include "core/constants.h"

#include <algorithm>
#include <cmath>
#include <vector>

// The vocoder kernels against a double-precision CPU reference that states what
// each of them computes. The end-to-end CPU/Metal parity test only compares
// audio energy, which a wrong edge or a dropped channel leaves untouched.

namespace metal_vocoder_test {

using namespace vocoder_reference;

struct VocoderDeleter {
    void operator()(kokopop::MetalVocoderState * s) const { kokopop::metal_vocoder_destroy(s); }
};
using VocoderPtr = std::unique_ptr<kokopop::MetalVocoderState, VocoderDeleter>;

void ref_resblock(Signal & x, int64_t t_n, int64_t c_n, const float * projs,
                  const kokopop::MetalResblockIterWeights iters[3]) {
    for (int i = 0; i < 3; ++i) {
        const auto & w = iters[i];
        const float * p = projs + i * 4 * c_n;
        Signal y = ref_adain_snake(x, t_n, c_n, w.adain1_norm_w, w.adain1_norm_b, p, p + c_n, w.snake1_alpha);
        y = ref_conv1d(y, t_n, c_n, w.conv1_w, w.conv1_b, w.conv1_kernel, 1, w.conv1_dilation, w.conv1_padding);
        y = ref_adain_snake(y, t_n, c_n, w.adain2_norm_w, w.adain2_norm_b, p + 2 * c_n, p + 3 * c_n, w.snake2_alpha);
        y = ref_conv1d(y, t_n, c_n, w.conv2_w, w.conv2_b, w.conv2_kernel, 1, w.conv2_dilation, w.conv2_padding);
        for (size_t j = 0; j < x.size(); ++j) x[j] += y[j];
    }
}

void make_iters(Weights & w, ggml_type type, int64_t c, int kernel, kokopop::MetalResblockIterWeights iters[3]) {
    const float ws = 0.8f / std::sqrt(static_cast<float>(c * kernel));
    for (int i = 0; i < 3; ++i) {
        const int d = KOKOPOP_RESBLOCK_DILATIONS[i];
        iters[i] = {
            w.vec(c, 0.3f, 1.0f), w.vec(c, 0.2f), w.vec(c, 0.3f, 1.0f),
            w.make(type, kernel * c, c, 1, ws), w.vec(c, 0.1f), kernel, d, (kernel * d - d) / 2,
            w.vec(c, 0.3f, 1.0f), w.vec(c, 0.2f), w.vec(c, 0.3f, 1.0f),
            w.make(type, kernel * c, c, 1, ws), w.vec(c, 0.1f), kernel, 1, kernel / 2,
        };
    }
}

/// One generator stage with small channel counts and Kokoro's two geometries.
struct Stage {
    Weights w;
    bool second;
    int64_t dec, c_in, c_out = 12, har_c = 22;
    int up_k, up_stride, up_pad, n_k, n_stride, n_pad;
    int64_t har_len, t_in, t_out;
    ggml_tensor * noise_w, * noise_b, * up_w, * up_b;
    kokopop::MetalResblockIterWeights noise[3], main[3][3];
    std::vector<float> projs;

    Stage(bool second_stage, int64_t decoder_len) : second(second_stage), dec(decoder_len) {
        c_in = second ? 20 : 24;
        up_k = second ? 12 : 20;  up_stride = second ? 6 : 10;  up_pad = second ? 3 : 5;
        n_k  = second ? 1 : 12;   n_stride  = second ? 1 : 6;   n_pad  = second ? 0 : 3;
        har_len = dec * 60 + 1;
        t_in    = second ? dec * 10 : dec;
        t_out   = second ? dec * 60 + 1 : dec * 10;
        noise_w = w.make(GGML_TYPE_F16, n_k * har_c, c_out, 1, 0.1f);
        noise_b = w.vec(c_out, 0.1f);
        up_w = w.make(GGML_TYPE_F16, up_k, c_out, c_in, 0.2f);
        up_b = w.vec(c_out, 0.1f);
        make_iters(w, GGML_TYPE_F16, c_out, second ? 11 : 7, noise);
        for (int i = 0; i < 3; ++i) make_iters(w, GGML_TYPE_F16, c_out, KOKOPOP_RESBLOCK_KERNELS[i], main[i]);
        projs = patterned(static_cast<size_t>(4 * 12 * c_out), 91, 0.3f);
    }

    bool run(kokopop::MetalVocoderState * s, const std::vector<float> & x, const std::vector<float> & har,
             std::vector<float> & out) const {
        out.assign(static_cast<size_t>(t_out * c_out), -7.0f);
        return kokopop::metal_vocoder_run_stage(
            s, x.data(), t_in, har.data(), har_len, har_c, projs.data(), c_out, c_out,
            out.data(), t_out, up_stride, up_pad, second, n_k, n_stride, n_pad,
            noise_w, noise_b, up_w, up_b, noise, main);
    }

    Signal reference(const std::vector<float> & x_in, const std::vector<float> & har) const {
        Signal x = widen(x_in);
        for (double & v : x) v = v < 0.0 ? v * 0.1 : v;
        Signal src = ref_conv1d(widen(har), har_len, har_c, noise_w, noise_b, n_k, n_stride, 1, n_pad);
        ref_resblock(src, t_out, c_out, projs.data(), noise);
        const int64_t t_up = second ? t_out - 1 : t_out;
        Signal up = ref_convt(x, t_in, up_w, up_b, up_stride, up_pad, t_up);
        Signal sink(src.size());
        for (int64_t c = 0; c < c_out; ++c) {
            for (int64_t t = 0; t < t_out; ++t) {
                const int64_t from = !second ? t : (t == 0 ? 1 : t - 1);
                sink[static_cast<size_t>(t + t_out * c)] =
                    up[static_cast<size_t>(from + t_up * c)] + src[static_cast<size_t>(t + t_out * c)];
            }
        }
        Signal out(sink.size(), 0.0);
        for (int i = 0; i < 3; ++i) {
            Signal branch = sink;
            ref_resblock(branch, t_out, c_out, projs.data() + (i + 1) * 12 * c_out, main[i]);
            for (size_t j = 0; j < out.size(); ++j) out[j] += branch[j] / 3.0;
        }
        return out;
    }
};

TEST_CASE("metal_vocoder_resblock_matches_reference") {
    VocoderPtr state(kokopop::metal_vocoder_create());
    if (!state) { MESSAGE("skipping: no Metal device"); return; }

    // Lengths around and below the receptive field (11 taps, dilation 5: 25
    // samples a side) and not multiples of any block size; channel counts that
    // are not multiples of the vector width.
    for (const int64_t t : {3, 8, 37, 64, 131}) {
        for (const int64_t c : {4, 10}) {
            for (const int kernel : KOKOPOP_RESBLOCK_KERNELS) {
                for (const ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
                    CAPTURE(t); CAPTURE(c); CAPTURE(kernel); CAPTURE(static_cast<int>(type));
                    Weights w;
                    kokopop::MetalResblockIterWeights iters[3];
                    make_iters(w, type, c, kernel, iters);
                    const auto x = patterned(static_cast<size_t>(t * c), 5);
                    const auto projs = patterned(static_cast<size_t>(12 * c), 6, 0.3f);
                    // A fresh state per weight set: constants are keyed by tensor.
                    VocoderPtr local(kokopop::metal_vocoder_create());
                    std::vector<float> out(x.size());
                    REQUIRE(kokopop::metal_vocoder_run_generator_resblocks(
                        local.get(), x.data(), out.data(), t, c, projs.data(), iters));
                    Signal want = widen(x);
                    ref_resblock(want, t, c, projs.data(), iters);
                    check_close(out, want, 2e-3);
                }
            }
        }
    }
}

TEST_CASE("metal_vocoder_conv_transpose_matches_reference") {
    VocoderPtr state(kokopop::metal_vocoder_create());
    if (!state) { MESSAGE("skipping: no Metal device"); return; }

    struct Case { int k, stride, crop; int64_t ic, oc, il; };
    Weights w;
    for (const Case & c : {Case{20, 10, 5, 24, 12, 7}, Case{12, 6, 3, 9, 6, 40}, Case{3, 2, 1, 5, 5, 1},
                           Case{4, 4, 0, 8, 7, 33}}) {
        CAPTURE(c.k); CAPTURE(c.il);
        ggml_tensor * weight = w.make(GGML_TYPE_F16, c.k, c.oc, c.ic, 0.5f);
        ggml_tensor * bias = w.vec(c.oc, 0.5f);
        ggml_tensor * x = ggml_new_tensor_2d(w.ctx, GGML_TYPE_F32, c.il, c.ic);
        const auto xv = patterned(static_cast<size_t>(c.il * c.ic), 9);
        std::copy(xv.begin(), xv.end(), static_cast<float *>(x->data));
        const int64_t ol = (c.il - 1) * c.stride - 2 * c.crop + c.k;
        ggml_tensor * y = ggml_new_tensor_2d(w.ctx, GGML_TYPE_F32, ol, c.oc);
        REQUIRE(kokopop::metal_vocoder_conv_transpose1d_crop_bias(state.get(), x, weight, bias, y, c.stride, c.crop));
        const float * data = static_cast<const float *>(y->data);
        check_close(std::vector<float>(data, data + ggml_nelements(y)),
                    ref_convt(widen(xv), c.il, weight, bias, c.stride, c.crop, ol), 1e-4);
    }
}

TEST_CASE("metal_vocoder_stage_matches_reference") {
    VocoderPtr state(kokopop::metal_vocoder_create());
    if (!state) { MESSAGE("skipping: no Metal device"); return; }

    for (const bool second : {false, true}) {
        // Growing then shrinking: the scratch buffers are reused across chunks.
        for (const int64_t dec : {4, 9, 3}) {
            CAPTURE(second); CAPTURE(dec);
            Stage stage(second, dec);
            const auto x = patterned(static_cast<size_t>(stage.t_in * stage.c_in), 21);
            const auto har = patterned(static_cast<size_t>(stage.har_len * stage.har_c), 22);
            VocoderPtr local(kokopop::metal_vocoder_create());
            std::vector<float> out;
            REQUIRE(stage.run(local.get(), x, har, out));
            check_close(out, stage.reference(x, har), 5e-3);
        }
    }
}

// The harmonic input was once considered unchanged when its address, its size
// and its first and last 8 bytes were. Every chunk that starts and ends in
// silence has the same 16 bytes there, and the allocator hands same-length
// chunks the same address: the second one was voiced with the pitch of the first.
TEST_CASE("metal_vocoder_stage_reads_new_harmonics_at_the_same_address") {
    VocoderPtr state(kokopop::metal_vocoder_create());
    if (!state) { MESSAGE("skipping: no Metal device"); return; }

    Stage stage(false, 4);
    const auto x = patterned(static_cast<size_t>(stage.t_in * stage.c_in), 21);
    std::vector<float> har = patterned(static_cast<size_t>(stage.har_len * stage.har_c), 22);
    std::vector<float> first, second;
    REQUIRE(stage.run(state.get(), x, har, first));
    for (size_t i = 2; i + 2 < har.size(); ++i) har[i] = -har[i];
    REQUIRE(stage.run(state.get(), x, har, second));
    check_close(second, stage.reference(x, har), 5e-3);
}

} // namespace metal_vocoder_test

#endif // KOKOPOP_HAS_METAL
