#pragma once

#include "arch/kokoro/kokoro_arch.h"

#include <cstdint>
#include <string>
#include <vector>

namespace kokopop {

struct KokoroFrontendProbe {
    std::vector<float> hidden;
    std::vector<float> durations;
    std::vector<float> style;
    std::vector<float> bert_embedding;
    int64_t n_tokens = 0;
    int64_t hidden_dim = 0;
    int64_t embedding_dim = 0;
};

struct KokoroGenerationProbe {
    std::vector<float> f0;
    std::vector<float> noise;
    std::vector<float> asr;
    std::vector<float> decoder;
    std::vector<float> audio;
    int64_t n_frames = 0;
    int64_t asr_dim = 0;
    int64_t decoder_dim = 0;
    int64_t decoder_len = 0;
};

// ---------------------------------------------------------------------------
// Internal helpers (defined in kokoro.cpp)
// ---------------------------------------------------------------------------

ggml_tensor * require_tensor(KokoroArch & model, const char * name, std::string & error);

/// Audio samples per duration frame (25 ms).
inline constexpr int KOKORO_FRAME_SAMPLES = 600;

/// Longest generation accepted, in frames: a full chunk (510 tokens and the
/// two boundary ones) with every token at the 50 frames the duration head can
/// express at speed 1.
inline constexpr int KOKORO_MAX_FRAMES = 512 * 50;

/// Frames a token lasts once its predicted duration is scaled by the speed, at
/// least one. The duration head bounds the prediction itself, so slowing speech
/// down stretches long tokens as much as short ones.
int duration_to_frames(float value, float speed);

/// Index of sample i of a signal of n samples extended by reflection about its
/// end points, as torch.stft(center=True) pads: x[2] x[1] | x[0] x[1] x[2] ...
/// Out of [0, n) when i lies further than n - 1 samples outside the signal.
constexpr int64_t reflect_index(int64_t i, int64_t n) {
    return i < 0 ? -i : i >= n ? 2 * (n - 1) - i : i;
}

// ---------------------------------------------------------------------------
// Graph operations (defined in graph_ops.cpp)
// ---------------------------------------------------------------------------

ggml_tensor * layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight, ggml_tensor * bias, float eps);
ggml_tensor * linear(ggml_context * ctx, ggml_tensor * weight, ggml_tensor * bias, ggml_tensor * x);
// x is [T, C] and bias [C]. The axis is fixed rather than guessed from the
// sizes, which cannot tell the two apart when T == C.
ggml_tensor * add_channel_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias);
// ggml_leaky_relu, unless the active backend has no kernel for it, in which
// case the mathematically identical relu(x) - slope*relu(-x) is emitted so the
// tensor stays on the device (see Backend::has_leaky_relu).
ggml_tensor * graph_leaky_relu(ggml_context * ctx, const KokoroArch & model, ggml_tensor * x, float slope);
// `model` selects the active backend's convolution path: a single CONV_2D node
// (Backend::prefers_direct_conv) or the CPU kernel of conv1d_kernel.h. Without
// it, or when the shapes and types do not fit, im2col + mul_mat. `bias` may be
// null.
ggml_tensor * conv1d(
    ggml_context * ctx, ggml_tensor * weight, ggml_tensor * bias, ggml_tensor * input,
    int stride, int padding, int dilation, int kernel_size, KokoroArch * model = nullptr);
ggml_tensor * conv_transpose1d_crop(
    ggml_context * ctx,
    ggml_tensor * weight,
    ggml_tensor * input,
    int stride,
    int crop_left,
    int out_len);
ggml_tensor * conv_transpose1d_crop_bias(
    ggml_context * ctx,
    KokoroArch & model,
    ggml_tensor * weight,
    ggml_tensor * input,
    ggml_tensor * bias,
    int stride,
    int crop_left,
    int out_len);
ggml_tensor * depthwise_pool_upsample(
    ggml_context * ctx,
    KokoroArch & model,
    ggml_tensor * x,
    const std::string & prefix,
    std::string & error);
ggml_context * init_scratch_context(
    KokoroArch & model, ScratchArena & arena, size_t mem_size,
    bool no_alloc, const char * label, std::string & error);
ggml_tensor * adain_1d(
    ggml_context * ctx,
    KokoroArch & model,
    ggml_tensor * x,
    ggml_tensor * style,
    const std::string & prefix,
    std::string & error);
ggml_tensor * adain_1d(
    ggml_context * ctx,
    ggml_tensor * x,
    ggml_tensor * style,
    const AdaIn1dWeights & weights);
ggml_tensor * adain_resblk1d(
    ggml_context * ctx,
    KokoroArch & model,
    ggml_tensor * x,
    ggml_tensor * style,
    const std::string & prefix,
    bool upsample,
    std::string & error);
ggml_tensor * ada_layer_norm(
    ggml_context * ctx,
    KokoroArch & model,
    ggml_tensor * x,
    ggml_tensor * style,
    const std::string & prefix,
    std::string & error);
ggml_tensor * graph_snake1d(
    ggml_context * ctx,
    ggml_tensor * x,
    ggml_tensor * alpha,
    const std::string & alpha_name,
    std::string & error);
ggml_tensor * graph_snake1d(
    ggml_context * ctx, KokoroArch & model, ggml_tensor * x,
    const std::string & alpha_name, std::string & error);
ggml_tensor * graph_generator_resblock(
    ggml_context * ctx,
    ggml_tensor * x,
    ggml_tensor * style,
    const std::string & prefix,
    int kernel_size,
    const GeneratorResblockWeights & weights,
    std::string & error,
    bool fused_snake = false,
    KokoroArch * model = nullptr);
ggml_tensor * graph_generator_resblock(
    ggml_context * ctx,
    KokoroArch & model,
    ggml_tensor * x,
    ggml_tensor * style,
    const std::string & prefix,
    int kernel_size,
    std::string & error);

// 3-branch main resblock + sum/3. `stage` selects resblocks.<stage*3+k>
// for k in 0..3. Returns a tensor with the same shape as x, equal to
// (resblock_0(x) + resblock_1(x) + resblock_2(x)) / 3.
//
// On Metal this is only reached as a fallback when graph_generator_stage_fused
// is unavailable (missing cached resblock). The normal Metal path fuses the
// entire stage including this sum.
ggml_tensor * graph_3branch_main_sum(
    ggml_context * ctx,
    KokoroArch & model,
    ggml_tensor * x,
    ggml_tensor * style,
    int stage,
    std::string & error);

// Fused per-stage generator op (replaces the entire body of one stage in
// audio_utils.cpp::ggml_generator). Performs leaky_relu | noise_conv |
// noise_resblock | conv_transpose1d | [pad_reflect_left1] | add |
// 3 main resblocks | sum/3 in a single Metal command buffer.
//
// Returns the post-stage x tensor (shape [T_post_pad, IC_x_out=64]).
// Returns nullptr when the fused path is not applicable (non-Metal backend,
// vocoder kernel unavailable, or any of the 4 stage resblocks not cached);
// caller falls back to the explicit per-op graph in that case.
//
// `stage` is 0 or 1. `har_t` is the harmonic STFT tensor (graph input).
ggml_tensor * graph_generator_stage_fused(
    ggml_context * ctx,
    KokoroArch & model,
    ggml_tensor * x,
    ggml_tensor * style,
    ggml_tensor * har_t,
    int stage,
    std::string & error);
ggml_tensor * duration_encoder(
    ggml_context * ctx,
    KokoroArch & model,
    ggml_tensor * x,
    ggml_tensor * style,
    int64_t n_steps,
    std::string & error);
ggml_tensor * text_encoder(
    ggml_context * ctx,
    KokoroArch & model,
    ggml_tensor * token_ids,
    ggml_tensor * duration_mask,
    int64_t n_tokens,
    std::string & error);
ggml_tensor * bidirectional_lstm(
    ggml_context * ctx,
    KokoroArch & model,
    ggml_tensor * input,
    const std::string & prefix,
    int64_t n_steps,
    std::string & error);

// ---------------------------------------------------------------------------
// Audio utilities (defined in audio_utils.cpp)
// ---------------------------------------------------------------------------

size_t generator_graph_size(int64_t decoder_len);

size_t frontend_graph_size(int64_t n_tokens);
size_t generation_graph_size(int64_t total_frames, int64_t n_tokens);

struct CpuTensor {
    int64_t channels = 0;
    int64_t length = 0;
    std::vector<float> data;

    float & at(int64_t c, int64_t t) {
        return data[static_cast<size_t>(c * length + t)];
    }

    float at(int64_t c, int64_t t) const {
        return data[static_cast<size_t>(c * length + t)];
    }
};

bool ggml_generator(
    KokoroArch & model, const CpuTensor & decoder,
    const std::vector<float> & f0,
    const std::vector<float> & style,
    std::vector<float> & audio,
    std::string & error);

// ---------------------------------------------------------------------------
// Main pipeline (defined in kokoro.cpp)
// ---------------------------------------------------------------------------

bool run_kokoro_frontend_probe(
    KokoroArch & model,
    const std::vector<uint32_t> & ids,
    const std::string & voice,
    KokoroFrontendProbe & probe,
    std::string & error,
    int64_t style_len = -1,
    const KokoroDiffusionOptions * diffusion = nullptr);

bool run_kokoro_generation_probe(
    KokoroArch & model,
    const std::vector<uint32_t> & ids,
    const std::string & voice,
    float speed,
    const KokoroFrontendProbe & frontend,
    KokoroGenerationProbe & probe,
    std::string & error,
    int64_t style_len = -1);

// Convenience overloads for callers that hold a `Model` (tools, tests, the
// benchmark): they resolve the KokoroArch behind it and fail with a clear
// message when the file is not a Kokoro model.

bool run_kokoro_frontend_probe(
    Model & model,
    const std::vector<uint32_t> & ids,
    const std::string & voice,
    KokoroFrontendProbe & probe,
    std::string & error,
    int64_t style_len = -1,
    const KokoroDiffusionOptions * diffusion = nullptr);

bool run_kokoro_generation_probe(
    Model & model,
    const std::vector<uint32_t> & ids,
    const std::string & voice,
    float speed,
    const KokoroFrontendProbe & frontend,
    KokoroGenerationProbe & probe,
    std::string & error,
    int64_t style_len = -1);

} // namespace kokopop
