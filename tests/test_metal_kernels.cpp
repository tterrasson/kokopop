#include "test_helpers.h"

#ifdef KOKOPOP_HAS_METAL

#include "backend/metal_lstm.h"
#include "backend/metal_stft.h"
#include "core/constants.h"

namespace {

struct MetalStftOwner {
    MetalStftState * state = metal_stft_create(KOKOPOP_STFT_N, KOKOPOP_STFT_HOP);
    ~MetalStftOwner() { metal_stft_destroy(state); }
};

} // namespace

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

#endif // KOKOPOP_HAS_METAL
