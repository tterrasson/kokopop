#include "test_helpers.h"
#include "vocoder_reference.h"

#include "arch/kokoro/adain_snake_kernel.h"
#include "arch/kokoro/conv1d_kernel.h"
#include "arch/kokoro/kokoro.h"

#include <ggml-cpu.h>

#include <atomic>
#include <limits>
#include <thread>
#include <vector>

// conv1d_kernel::run and the fused AdaIN + Snake pass against the
// double-precision reference.

namespace vocoder_cpu_kernels_test {

using namespace vocoder_reference;
namespace conv = kokopop::conv1d_kernel;
namespace ads = kokopop::adain_snake_kernel;

constexpr float UNWRITTEN = std::numeric_limits<float>::quiet_NaN();

std::vector<float> run_conv(const conv::Shape & s, const std::vector<float> & x, const ggml_tensor * w,
                            const ggml_tensor * bias, int n_threads) {
    // The sentinel makes an output value no unit of work covers fail the check.
    std::vector<float> y(static_cast<size_t>(s.ol * s.oc), UNWRITTEN);
    std::atomic<int64_t> next{0};
    const auto work = [&] { conv::run(s, x.data(), w->data, w->type,
                                          bias != nullptr ? static_cast<const float *>(bias->data) : nullptr,
                                          y.data(), next); };
    std::vector<std::thread> threads;
    for (int i = 1; i < n_threads; ++i) threads.emplace_back(work);
    work();
    for (auto & t : threads) t.join();
    return y;
}

void check_conv(ggml_type type, int64_t il, int64_t ic, int64_t oc, int k, int dilation, int padding, int n_threads) {
    CAPTURE(type); CAPTURE(il); CAPTURE(ic); CAPTURE(oc); CAPTURE(k); CAPTURE(dilation); CAPTURE(padding);
    Weights w;
    const ggml_tensor * weight = w.make(type, k, ic, oc, 0.1f);
    const ggml_tensor * bias = w.vec(oc, 0.5f);
    const std::vector<float> x = patterned(static_cast<size_t>(il * ic), 17);
    const conv::Shape s{il, ic, il + int64_t{2} * padding - static_cast<int64_t>(dilation) * (k - 1), oc, k, dilation, padding};
    REQUIRE_GT(s.ol, 0);
    check_close(run_conv(s, x, weight, bias, n_threads),
                ref_conv1d(widen(x), il, ic, weight, bias, k, 1, dilation, padding), 1e-5);
}

TEST_CASE("conv1d_kernel_matches_reference") {
    for (const ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        // Kokoro's geometries, at a length that is no multiple of tile or block.
        for (const int k : {3, 7, 11}) {
            for (const int d : {1, 3, 5}) check_conv(type, 1057, 8, 8, k, d, (k * d - d) / 2, 1);
        }
        check_conv(type, 601, 22, 12, 1, 1, 0, 1);
        // Channel counts that leave a partial group, and unpadded output.
        for (int64_t oc = 1; oc <= 6; ++oc) check_conv(type, 100, 3, oc, 5, 2, 0, 1);
    }
}

TEST_CASE("conv1d_kernel_handles_inputs_shorter_than_a_tile_or_the_kernel") {
    for (int64_t il = 1; il <= 40; ++il) {
        check_conv(GGML_TYPE_F16, il, 5, 6, 3, 1, 1, 1);
        check_conv(GGML_TYPE_F16, il, 5, 6, 11, 5, 25, 1);  // 51 taps wide
    }
}

TEST_CASE("conv1d_kernel_output_does_not_depend_on_the_thread_count") {
    check_conv(GGML_TYPE_F16, 4096, 16, 18, 7, 3, 9, 4);

    Weights w;
    const ggml_tensor * weight = w.make(GGML_TYPE_F16, 7, 16, 18, 0.1f);
    const std::vector<float> x = patterned(4096 * 16, 5);
    const conv::Shape s{4096, 16, 4096, 18, 7, 3, 9};
    CHECK(run_conv(s, x, weight, nullptr, 1) == run_conv(s, x, weight, nullptr, 5));
}

TEST_CASE("adain_snake_kernel_matches_reference") {
    // Alphas from the slow end to one that puts |alpha * v| near 100.
    const std::vector<float> alphas = {0.05f, 1.0f, -2.5f, 25.0f};
    const int64_t c_n = static_cast<int64_t>(alphas.size());
    for (const int64_t n : {1, 3, 8, 255, 256, 257, 5003}) {
        CAPTURE(n);
        Weights w;
        const ggml_tensor * nw = w.vec(c_n, 0.3f, 1.0f), * nb = w.vec(c_n, 0.5f);
        ggml_tensor * alpha = w.vec(c_n, 0.0f);
        std::copy(alphas.begin(), alphas.end(), static_cast<float *>(alpha->data));
        const std::vector<float> gamma = patterned(alphas.size(), 7, 0.4f), beta = patterned(alphas.size(), 8, 0.4f);
        // The offset is what the instance norm has to remove.
        std::vector<float> x = patterned(static_cast<size_t>(n * c_n), 9, 3.0f);
        for (float & v : x) v += 2.0f;

        std::vector<float> y(x.size(), UNWRITTEN);
        for (int64_t c = 0; c < c_n; ++c) {
            const size_t i = static_cast<size_t>(c);
            ads::run_channel(y.data() + c * n, x.data() + c * n, n,
                             {static_cast<float>(value(nw, c)), static_cast<float>(value(nb, c)),
                              gamma[i], beta[i], alphas[i]});
        }
        // sin^2(a v) / a moves by at most 2 |dv|, so one bound fits every alpha.
        check_close(y, ref_adain_snake(widen(x), n, c_n, nw, nb, gamma.data(), beta.data(), alpha), 5e-6);
    }
}

TEST_CASE("adain_snake_kernel_vector_and_scalar_paths_agree") {
    const std::vector<float> x = patterned(1024, 3, 40.0f);
    for (const float alpha : {0.3f, 1.0f, 7.0f}) {
        CAPTURE(alpha);
        std::vector<float> fast(x.size()), slow(x.size());
        const ads::Affine a{0.25f, 1.5f, -0.5f};
        ads::snake(fast.data(), x.data(), 1024, a, alpha);
        ads::snake_scalar(slow.data(), x.data(), 1024, a, alpha);
        check_close(fast, widen(slow), 2e-5);
    }
}

TEST_CASE("channel_bias_follows_channels_when_length_equals_channel_count") {
    // The axis used to be guessed from the sizes, and 512 frames of 512
    // channels got their bias along time.
    ggml_context * ctx = ggml_init({1024 * 1024, nullptr, false});
    constexpr int64_t n = 4;
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n);
    ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    std::fill_n(static_cast<float *>(x->data), n * n, 0.0f);
    for (int i = 0; i < n; ++i) static_cast<float *>(bias->data)[i] = static_cast<float>(i);
    ggml_tensor * y = kokopop::add_channel_bias(ctx, x, bias);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    REQUIRE_EQ(ggml_graph_compute_with_ctx(ctx, graph, 1), GGML_STATUS_SUCCESS);
    for (int64_t c = 0; c < n; ++c) {
        for (int64_t t = 0; t < n; ++t) {
            CHECK_EQ(static_cast<const float *>(y->data)[t + n * c], static_cast<float>(c));
        }
    }
    ggml_free(ctx);
}

} // namespace vocoder_cpu_kernels_test
