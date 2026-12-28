#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <ggml.h>
#include <ggml-backend.h>

#include "kokopop.h"
#include "model/arch.h"

namespace kokopop {

// Shared utilities for backend implementations.
inline size_t backend_mib(size_t value) {
    return value * 1024ull * 1024ull;
}

/// ggml object/graph metadata for a graph of this size, floored at `margin`.
inline size_t graph_context_bytes_with_margin(size_t n_tensors, size_t n_nodes,
                                              size_t margin) {
    const size_t nodes = n_nodes > 0 ? n_nodes : 1;
    const size_t meta  = n_tensors * ggml_tensor_overhead()
                       + ggml_graph_overhead_custom(nodes, /*grads=*/false);
    return meta > margin ? meta : margin;
}

// Abstract backend interface — zero #ifdef GGML_USE_METAL in inference code.
// Each concrete backend encapsulates its own graph-execution strategy and I/O.
struct Backend {
    virtual ~Backend() = default;

    // ---- Graph lifecycle (called in order by the inference pipeline) ----

    // Prepare the backend for a new graph execution.
    // Reset the scheduler before assigning/allocating a new graph.
    virtual void sched_reset() = 0;

    // Allocate backend resources for the given graph.
    // Returns false on allocation failure.
    // Calls ggml_backend_sched_alloc_graph after ensuring the scheduler is
    // large enough for the graph.
    virtual bool sched_alloc_graph(ggml_cgraph * graph) = 0;

    // ---- Deferred tensor initialization ----

    // Clear all pending tensor inits queued since last clear.
    virtual void clear_pending_inits() = 0;

    // Queue a tensor to be initialized from host bytes on the next apply.
    virtual void queue_tensor_data(ggml_tensor * tensor, const void * data, size_t size) = 0;

    // Queue a tensor to be zero-initialized on the next apply.
    virtual void queue_zero_tensor(ggml_tensor * tensor) = 0;

    // Queue a tensor to be filled with a specific value on the next apply.
    virtual void queue_f32_tensor(ggml_tensor * tensor, float value) = 0;

    // Apply all queued tensor initializations.
    // Must be called after sched_alloc_graph() (when tensor->buffer is valid).
    // Returns false on error.
    virtual bool apply_pending_inits() = 0;

    // Hint the scheduler that `tensor` should be computed on the CPU sub-
    // backend. Used to pin precision-critical ops (e.g. the duration predictor
    // LSTM) to CPU on GPU backends that exhibit fp16 drift (MoltenVK). Default
    // no-op for backends without a CPU fallback. Must be called between graph
    // build and sched_alloc_graph(); applied lazily on next alloc.
    virtual void defer_cpu_assignment(ggml_tensor * tensor) { (void)tensor; }

    /// False when the backend has no LEAKY_RELU kernel, so ggml-sched would
    /// bounce the tensor to the CPU sub-backend and back. Graph builders then
    /// emit the equivalent relu/neg/scale/sub chain instead (see
    /// graph_leaky_relu). Only worth doing where it is true: on the CPU the
    /// decomposition is three extra passes over the tensor for nothing.
    virtual bool has_leaky_relu() const { return true; }

    /// True when a convolution should be emitted as a direct CONV_2D rather
    /// than im2col + mul_mat. im2col materialises [OW*KW, IC] floats: for the
    /// Kokoro vocoder that is ~490 MiB written and read back per convolution,
    /// which measured as 65% of total OpenCL time on an Adreno 630. Backends
    /// with a real direct-convolution kernel should say true; the CPU should
    /// not, its im2col + blocked gemm is faster than a naive direct loop.
    virtual bool prefers_direct_conv() const { return false; }

    // ---- Graph execution ----

    // Execute the graph.
    // Execute the graph through the backend scheduler.
    virtual ggml_status compute(ggml_context * ctx, ggml_cgraph * graph) = 0;

    // ---- Tensor I/O ----

    // Write host data into a backend tensor.
    virtual void tensor_set(ggml_tensor * t, const void * data,
                            size_t offset, size_t size) = 0;

    // Read backend tensor data into host buffer.
    virtual void tensor_get(ggml_tensor * t, void * data,
                            size_t offset, size_t size) = 0;

    // Buffer type used for persistent model weights.
    virtual ggml_backend_buffer_type_t weight_buffer_type() const = 0;

    // Human-readable backend name for display purposes.
    virtual const char * label() const { return "CPU"; }

    // Backend enum value stored on Model after AUTO has been resolved.
    virtual int32_t type() const { return KOKOPOP_BACKEND_CPU; }

    // Optional: tag the next compute call with a label (e.g. "frontend",
    // "generation", "generator"). Backends may use it for diagnostics or
    // selective compute (KOKOPOP_METAL_RUN_ONLY). Default: no-op.
    virtual void set_active_label(const char * label) { (void)label; }

    // Optional: hint the number of input tokens for the upcoming graph.
    // Backends may use it to decide whether to offload to GPU (Metal only
    // benefits above a minimum batch size). Default: no-op.
    virtual void set_input_tokens(int n_tokens) { (void)n_tokens; }

    // Pre-load a dequantized LSTM recurrent weight matrix for the fused LSTM
    // kernel.  Called once per LSTM direction at model-load time.
    //   key     : logical tensor name (e.g. "kokopop.text_encoder.lstm.weight_hh_l0")
    //   w_hh_f32: [H, 4*H] F32 (ggml col-major: ne[0]=H is fast dim)
    //   H / four_H: hidden size and 4*hidden
    // Default: no-op (CPU backend runs the recurrence entirely in C++).
    virtual void preload_lstm_whh(const std::string & key,
                                   const float * w_hh_f32, int H, int four_H) {
        (void)key; (void)w_hh_f32; (void)H; (void)four_H;
    }

    // Return the fused LSTM kernel handle cast to void* (null for CPU backend).
    // Used by graph_ops::lstm_direction to fill LstmCustomParams::metal_kernel.
    virtual void * metal_lstm_kernel() const { return nullptr; }

    // Return the Metal STFT kernel handle cast to void* (null for CPU backend).
    // Used by cpu_harmonic_stft to dispatch the DFT on the GPU.
    virtual void * metal_stft_kernel() const { return nullptr; }

    // Return the Metal vocoder kernel handle cast to void*
    // (null for CPU backend). Used by selected custom ggml nodes.
    virtual void * metal_vocoder_kernel() const { return nullptr; }


    // ---- Context sizing ----

    /// Bytes to reserve for a ggml graph context sized for `n_tensors` tensors
    /// and `n_nodes` nodes.
    ///
    /// The graph contexts are created with `no_alloc=true`, so tensor *data*
    /// never lives in them; what has to fit is ggml's own object and graph
    /// metadata. An architecture that also stages data through the context adds
    /// its own estimate on top of this value (see
    /// arch/kokoro/kokoro_arch.h for Kokoro's three formulas).
    ///
    /// The result is floored at a per-backend margin covering submission
    /// bookkeeping and the extra nodes ggml-sched splices in when it bounces a
    /// tensor between sub-backends. Metal needs noticeably more of it, so it
    /// overrides this method rather than the margin being one global constant.
    virtual size_t graph_context_bytes(size_t n_tensors, size_t n_nodes) const {
        return graph_context_bytes_with_margin(n_tensors, n_nodes, backend_mib(16));
    }
};

inline size_t backend_graph_capacity(ggml_cgraph * graph) {
    const size_t need = static_cast<size_t>(std::max(1, ggml_graph_size(graph)));
    return std::max<size_t>(GGML_DEFAULT_GRAPH_SIZE, need + 1024);
}

inline uint64_t backend_graph_signature(ggml_cgraph * graph) {
    uint64_t h = 1469598103934665603ull;
    const int n_nodes = graph != nullptr ? ggml_graph_n_nodes(graph) : 0;

    auto mix = [&h](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };

    mix(static_cast<uint64_t>(n_nodes));
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == nullptr) {
            mix(0);
            continue;
        }

        mix(static_cast<uint64_t>(node->op));
        mix(static_cast<uint64_t>(node->type));
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            mix(static_cast<uint64_t>(node->ne[d]));
        }
    }

    return h;
}

struct PendingInit {
    ggml_tensor * tensor = nullptr;
    std::vector<uint8_t> bytes;
    bool zero = false;
};

/// Shared boilerplate for the six ggml-sched-based backends (CPU, Metal, CUDA,
/// Vulkan, OpenCL, WebGPU): scheduler lifecycle, deferred tensor inits and
/// tensor I/O are identical, so they live here once. Concrete backends provide
/// only their sub-backend list (`sched_backends()`), device setup and any
/// backend-specific compute behavior.
class SchedBackendBase : public Backend {
public:
    // Concrete destructors must call free_scheduler() before freeing their
    // sub-backends: scheduler cleanup still uses those backends.
    ~SchedBackendBase() override { free_scheduler(); }

    void sched_reset() override {
        if (sched_ != nullptr) {
            ggml_backend_sched_reset(sched_);
        }
        // Callers may reset after building the graph, so preserve its pins.
    }

    bool sched_alloc_graph(ggml_cgraph * graph) override {
        if (!ensure_scheduler(graph)) {
            return false;
        }
        configure_sched_callbacks();
        on_scheduler_ready(graph);
        return ggml_backend_sched_alloc_graph(sched_, graph);
    }

    void clear_pending_inits() override {
        pending_inits_.clear();
        pending_inits_.reserve(64);
        // This marks the start of a new graph, including after an abandoned
        // graph. Do not carry its raw tensor pointers into the new one.
        cpu_assignments_.clear();
    }

    void queue_tensor_data(ggml_tensor * tensor, const void * data, size_t size) override {
        if (tensor == nullptr || data == nullptr || size == 0) {
            return;
        }
        PendingInit init;
        init.tensor = tensor;
        init.bytes.resize(size);
        std::memcpy(init.bytes.data(), data, size);
        pending_inits_.push_back(std::move(init));
    }

    void queue_zero_tensor(ggml_tensor * tensor) override {
        if (tensor == nullptr) {
            return;
        }
        PendingInit init;
        init.tensor = tensor;
        init.zero = true;
        pending_inits_.push_back(std::move(init));
    }

    void queue_f32_tensor(ggml_tensor * tensor, float value) override {
        if (tensor == nullptr) {
            return;
        }
        GGML_ASSERT(tensor->type == GGML_TYPE_F32 && "queue_f32_tensor expects an F32 tensor");
        const size_t n = static_cast<size_t>(ggml_nelements(tensor));
        PendingInit init;
        init.tensor = tensor;
        init.bytes.resize(n * sizeof(float));
        auto * dst = reinterpret_cast<float *>(init.bytes.data());
        std::fill(dst, dst + n, value);
        pending_inits_.push_back(std::move(init));
    }

    bool apply_pending_inits() override {
        for (const PendingInit & init : pending_inits_) {
            if (init.tensor == nullptr) {
                continue;
            }
            GGML_ASSERT(tensor_has_backend_buffer(init.tensor) &&
                        "pending init tensor buffer not set before apply_pending_inits");
            const size_t nbytes = ggml_nbytes(init.tensor);
            if (init.zero) {
                ggml_backend_tensor_memset(init.tensor, 0, 0, nbytes);
                continue;
            }
            if (!init.bytes.empty()) {
                GGML_ASSERT(init.bytes.size() <= nbytes && "pending init exceeds tensor size");
                ggml_backend_tensor_set(init.tensor, init.bytes.data(), 0, init.bytes.size());
            }
        }
        pending_inits_.clear();
        return true;
    }

    ggml_status compute(ggml_context * ctx, ggml_cgraph * graph) override {
        (void) ctx;
        GGML_ASSERT(sched_ != nullptr && "compute called before sched_alloc_graph");
        GGML_ASSERT(graph != nullptr);
        return ggml_backend_sched_graph_compute(sched_, graph);
    }

    void tensor_set(ggml_tensor * tensor, const void * data, size_t offset, size_t size) override {
        if (tensor == nullptr || data == nullptr || size == 0) {
            return;
        }
        GGML_ASSERT(tensor_has_backend_buffer(tensor) &&
                    "tensor buffer not set before backend tensor_set");
        GGML_ASSERT(offset + size <= ggml_nbytes(tensor) &&
                    "backend tensor_set exceeds tensor size");
        ggml_backend_tensor_set(tensor, data, offset, size);
    }

    void tensor_get(ggml_tensor * tensor, void * data, size_t offset, size_t size) override {
        if (tensor == nullptr || data == nullptr || size == 0) {
            return;
        }
        GGML_ASSERT(tensor_has_backend_buffer(tensor) &&
                    "tensor buffer not set before backend tensor_get");
        GGML_ASSERT(offset + size <= ggml_nbytes(tensor) &&
                    "backend tensor_get exceeds tensor size");
        ggml_backend_tensor_get(tensor, data, offset, size);
    }

    void defer_cpu_assignment(ggml_tensor * tensor) override {
        if (tensor != nullptr) {
            cpu_assignments_.push_back(tensor);
        }
    }

    static bool tensor_has_backend_buffer(const ggml_tensor * tensor) {
        return tensor != nullptr &&
               (tensor->buffer != nullptr ||
                (tensor->view_src != nullptr && tensor->view_src->buffer != nullptr));
    }

protected:
    /// Sub-backend array handed to ggml_backend_sched_new (GPU first, CPU last).
    virtual ggml_backend_t * sched_backends(size_t & n) = 0;
    /// CPU fallback sub-backend used to pin deferred tensors, or null.
    virtual ggml_backend_t cpu_fallback_backend() const { return nullptr; }

    // ggml_backend_sched_new flags.
    bool sched_op_offload_ = false;
    bool sched_split_graph_ = false;
    // false: recreate the scheduler for every graph (CPU policy — chunk-
    // dependent shapes must not reuse stale allocation state); true: cache
    // it by graph signature + capacity (GPU backends).
    bool cache_scheduler_ = true;

    /// Hook run after the scheduler exists and before alloc_graph, e.g. to
    /// set an eval trace callback.
    virtual void configure_sched_callbacks() {}
    /// Hook run after the scheduler exists and before alloc_graph. Default
    /// pins the deferred CPU assignments.
    virtual void on_scheduler_ready(ggml_cgraph * /*graph*/) {
        apply_cpu_assignments();
    }

    bool ensure_scheduler(ggml_cgraph * graph) {
        GGML_ASSERT(graph != nullptr);
        const size_t required = std::max<size_t>(
            GGML_DEFAULT_GRAPH_SIZE,
            backend_graph_capacity(graph));
        const uint64_t signature = backend_graph_signature(graph);

        if (sched_ != nullptr &&
            (!cache_scheduler_ || sched_signature_ != signature || sched_capacity_ < required)) {
            free_scheduler();
        }
        if (sched_ != nullptr) {
            return true;
        }

        size_t n = 0;
        ggml_backend_t * backends = sched_backends(n);
        sched_ = ggml_backend_sched_new(
            backends, nullptr, static_cast<int>(n), required,
            sched_op_offload_, sched_split_graph_);
        if (sched_ != nullptr) {
            sched_capacity_ = required;
            sched_signature_ = signature;
        }
        return sched_ != nullptr;
    }

    void free_scheduler() {
        if (sched_ != nullptr) {
            ggml_backend_sched_free(sched_);
            sched_ = nullptr;
        }
        sched_capacity_ = 0;
        sched_signature_ = 0;
    }

    void apply_cpu_assignments() {
        ggml_backend_t cpu = cpu_fallback_backend();
        if (cpu == nullptr) {
            cpu_assignments_.clear();
            return;
        }
        for (ggml_tensor * t : cpu_assignments_) {
            if (t != nullptr) {
                ggml_backend_sched_set_tensor_backend(sched_, t, cpu);
            }
        }
        cpu_assignments_.clear();
    }

    ggml_backend_sched_t sched_ = nullptr;
    size_t sched_capacity_ = 0;
    uint64_t sched_signature_ = 0;
    std::vector<PendingInit> pending_inits_;
    std::vector<ggml_tensor *> cpu_assignments_;
};

struct MetalVocoderConvTransposeParams {
    void * kernel = nullptr;
    const ggml_tensor * bias = nullptr;
    int stride = 1;
    int crop_left = 0;
};

// Params for the Metal generator-resblock custom-op node.
// weights is a type-erased const GeneratorResblockWeights * (cast in graph_ops.cpp).
struct MetalGeneratorResblockParams {
    void       * kernel     = nullptr;  // MetalVocoderState *
    const void * weights    = nullptr;  // const GeneratorResblockWeights *
    int          kernel_size = 3;
    int64_t      style_dim   = 0;
    bool         failed      = false;    // set by the callback, read after compute
};

// Params for the fused per-stage generator custom-op. One callback runs:
//   leaky_relu(x, 0.1) | conv1d_strided(har, noise_conv) | resblock(noise)
//   | conv_transpose1d(x, up) | [pad_reflect_left1] | add x += x_source
//   | for k in 0..3: branch_k = resblock_k(x); sum(b0,b1,b2)/3
// in a single Metal command buffer per stage.
struct MetalGeneratorStageParams {
    void       * kernel = nullptr;        // MetalVocoderState *

    // har_t graph-input tensor (data pointer valid at callback time).
    const ggml_tensor * har_t = nullptr;

    // Noise conv1d (har → x_source)
    const ggml_tensor * noise_conv_w = nullptr;
    const ggml_tensor * noise_conv_b = nullptr;
    int                 noise_kernel  = 0;
    int                 noise_stride  = 0;
    int                 noise_padding = 0;

    // Upsampling conv_transpose1d
    const ggml_tensor * up_w = nullptr;
    const ggml_tensor * up_b = nullptr;
    int                 up_stride  = 0;
    int                 up_padding = 0;

    // True for stage 1 (left-reflect pad by 1 after convt).
    bool                pad_reflect_left1 = false;

    // Noise resblock (kernel_size = noise_kernel_size).
    const void *        noise_resblock = nullptr;   // GeneratorResblockWeights *
    int                 noise_kernel_size = 0;

    // 3 main resblocks (kernel_size matches KOKOPOP_RESBLOCK_KERNELS).
    const void *        main_resblocks[3] = {nullptr, nullptr, nullptr};  // GeneratorResblockWeights *
    int                 main_kernel_sizes[3] = {3, 7, 11};

    // Style dim (read from any cached gamma weight).
    int64_t             style_dim = 0;

    bool                failed = false;  // set by the callback, read after compute
};

// Factory: creates a CPU backend (always available).
std::unique_ptr<Backend> create_cpu_backend(int32_t n_threads);

// Factory: create the backend for the given request.
// requested: KOKOPOP_BACKEND_AUTO (0), KOKOPOP_BACKEND_CPU (1),
//            KOKOPOP_BACKEND_METAL (2), KOKOPOP_BACKEND_CUDA (3),
//            KOKOPOP_BACKEND_VULKAN (4), KOKOPOP_BACKEND_OPENCL (5),
//            KOKOPOP_BACKEND_WEBGPU (6)
//
// `arch_hint` is the architecture declared by the GGUF being loaded. AUTO uses
// it because the right answer differs per architecture: Kokoro is worth
// offloading, a sub-megaparameter sanoTTS voice is not obviously so. An
// explicit request is always honoured.
std::unique_ptr<Backend> create_backend(
    int32_t requested, int32_t n_threads, Arch arch_hint, std::string & error);

/// Overload for callers with no GGUF in hand (tests, backend probes).
inline std::unique_ptr<Backend> create_backend(
    int32_t requested, int32_t n_threads, std::string & error) {
    return create_backend(requested, n_threads, Arch::Unknown, error);
}

} // namespace kokopop
