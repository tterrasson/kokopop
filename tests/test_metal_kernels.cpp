#include "test_helpers.h"

#ifdef KOKOPOP_HAS_METAL

#include "backend/metal_lstm.h"
#include "backend/metal_stft.h"
#include "core/constants.h"

#include <objc/message.h>
#include <objc/objc.h>

extern "C" id MTLCreateSystemDefaultDevice(void);

namespace {

/// Bytes of GPU memory this process currently holds.
size_t metal_allocated_bytes() {
    // The system default device is one shared object; do not release it here.
    static id device = MTLCreateSystemDefaultDevice();
    using Getter = unsigned long (*)(id, SEL);
    return device == nullptr ? 0
        : reinterpret_cast<Getter>(objc_msgSend)(device, sel_registerName("currentAllocatedSize"));
}

struct MetalStftOwner {
    MetalStftState * state = metal_stft_create(KOKOPOP_STFT_N, KOKOPOP_STFT_HOP);
    ~MetalStftOwner() { metal_stft_destroy(state); }
};

} // namespace

TEST_CASE("metal_stft_matches_torch_reflect_padding") {
    using namespace kokopop;
    MetalStftOwner stft;
    if (stft.state == nullptr) {
        MESSAGE("skipped: no Metal device");
        return;
    }

    constexpr int n_fft = KOKOPOP_STFT_N;
    constexpr int bins = n_fft / 2 + 1;
    const int n_samples = 60;
    const int frames = n_samples / KOKOPOP_STFT_HOP + 1;
    std::vector<float> source(n_samples);
    for (int i = 0; i < n_samples; ++i) {
        source[i] = 0.4f * std::sin(0.37f * i) + 0.01f * i;
    }
    std::vector<float> har(static_cast<size_t>(2 * bins * frames), -1.0f);
    REQUIRE(metal_stft_compute(stft.state, source.data(), har.data(), n_samples, frames));

    const double pi = std::acos(-1.0);
    for (int f = 0; f < frames; ++f) {
        for (int k = 0; k < bins; ++k) {
            double re = 0.0;
            double im = 0.0;
            for (int n = 0; n < n_fft; ++n) {
                // torch.stft(center=True): mirror without repeating the edge.
                int src = f * KOKOPOP_STFT_HOP + n - n_fft / 2;
                if (src < 0) src = -src;
                if (src >= n_samples) src = 2 * n_samples - src - 2;
                const double w = 0.5 - 0.5 * std::cos(2.0 * pi * n / n_fft);
                re += source[src] * w * std::cos(2.0 * pi * k * n / n_fft);
                im -= source[src] * w * std::sin(2.0 * pi * k * n / n_fft);
            }
            const double mag = har[static_cast<size_t>(k * frames + f)];
            const double phase = har[static_cast<size_t>((k + bins) * frames + f)];
            CHECK_NEAR(mag * std::cos(phase), re, 1e-4);
            CHECK_NEAR(mag * std::sin(phase), im, 1e-4);
        }
    }
}

TEST_CASE("metal_kernels_report_calls_they_did_not_run") {
    using namespace kokopop;
    MetalStftOwner stft;
    if (stft.state != nullptr) {
        std::vector<float> in(22, 0.0f);
        std::vector<float> out(64, 0.0f);
        CHECK_FALSE(metal_stft_compute(stft.state, in.data(), out.data(), 0, 1));
        CHECK_FALSE(metal_stft_compute(nullptr, in.data(), out.data(), 20, 1));
        CHECK_FALSE(metal_istft_compute(stft.state, in.data(), out.data(), 1, 0));
        CHECK_FALSE(metal_istft_compute(stft.state, nullptr, out.data(), 1, 5));
    }

    MetalLstmKernelState * lstm = metal_lstm_create();
    if (lstm == nullptr) {
        MESSAGE("skipped: no Metal device");
        return;
    }
    constexpr int H = 256;
    std::vector<float> gates(4 * H, 0.0f);
    std::vector<float> bias(4 * H, 0.0f);
    std::vector<float> out(H, 7.0f);
    // The recurrent matrix was never preloaded: nothing may claim success.
    CHECK_FALSE(metal_lstm_run(lstm, "missing", gates.data(), bias.data(), out.data(), H, 1, false));
    CHECK_FALSE(metal_lstm_run(lstm, "missing", gates.data(), bias.data(), out.data(), 128, 1, false));
    CHECK_EQ(out[0], 7.0f);

    const std::vector<float> w_hh(static_cast<size_t>(4 * H * H), 0.0f);
    metal_lstm_preload_whh(lstm, "w", w_hh.data(), H, 4 * H);
    CHECK(metal_lstm_run(lstm, "w", gates.data(), bias.data(), out.data(), H, 1, false));
    CHECK_EQ(out[0], 0.0f);
    metal_lstm_destroy(lstm);
}

TEST_CASE("metal_kernels_release_gpu_memory") {
    // The kernel states hold their Metal objects as plain members, so only ARC
    // releases them: on destruction, and when a scratch buffer is outgrown.
    using namespace kokopop;
    constexpr int H = 256;
    const std::vector<float> w_hh(static_cast<size_t>(4 * H * H), 0.0f);
    const std::vector<float> gates(static_cast<size_t>(4 * H * 64), 0.0f);
    const std::vector<float> source(1 << 20, 0.0f);
    std::vector<float> out(static_cast<size_t>(22 * (1 << 17)), 0.0f);

    const auto cycle = [&] {
        MetalStftOwner stft;
        MetalLstmKernelState * lstm = metal_lstm_create();
        if (stft.state == nullptr || lstm == nullptr) {
            metal_lstm_destroy(lstm);
            return false;
        }
        for (int shift = 14; shift <= 20; shift += 2) {
            const int n = 1 << shift;
            CHECK(metal_stft_compute(stft.state, source.data(), out.data(), n, n / 8));
        }
        metal_lstm_preload_whh(lstm, "w", w_hh.data(), H, 4 * H);
        CHECK(metal_lstm_run(lstm, "w", gates.data(), gates.data(), out.data(), H, 64, false));
        metal_lstm_destroy(lstm);
        return true;
    };

    if (!cycle()) {
        MESSAGE("skipped: no Metal device");
        return;
    }
    const size_t before = metal_allocated_bytes();
    for (int i = 0; i < 4; ++i) cycle();
    const size_t after = metal_allocated_bytes();
    CHECK_MESSAGE(after < before + (size_t{8} << 20),
                  "leaked ", (after - before) >> 20, " MiB over 4 cycles");
}

#endif // KOKOPOP_HAS_METAL
