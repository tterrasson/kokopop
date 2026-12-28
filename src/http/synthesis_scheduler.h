#pragma once

#include "http/request_context.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace kokopop {

/// SynthesisScheduler: round-robin worker for interleaved chunk inference.
///
/// Architecture:
///   - One worker thread that processes requests in round-robin order.
///   - Each request goes through two phases:
///       1. PREPARING: chunking + phonemization (no GGML)
///       2. INFERRING: one chunk at a time (GGML, serialized)
///   - After inferring a chunk, the request is re-enqueued at the end
///     if it has more chunks (round-robin interleaving).
///   - Back-pressure: a request whose output queue is full (client is slow)
///     is skipped until it has room; the worker sleeps when all of them are.
///
/// Thread-safety:
///   - The worker loop is the only thread that calls infer_chunk().
///   - submit() can be called from any thread.
///   - The output callback runs on the worker thread.
class SynthesisScheduler {
public:
    explicit SynthesisScheduler(Model & model);
    ~SynthesisScheduler();

    SynthesisScheduler(const SynthesisScheduler &) = delete;
    SynthesisScheduler & operator=(const SynthesisScheduler &) = delete;

    /// Called after a request gained output or reached a final state, so that
    /// a consumer can sleep instead of polling. Set it before submitting.
    void set_output_callback(std::function<void()> callback) {
        _on_output = std::move(callback);
    }

    /// Submit a new synthesis request. Returns the RequestContext.
    /// `chunk_config_override`, when present, replaces the mode's preset: start
    /// from that preset to change a few fields.
    std::shared_ptr<RequestContext> submit(
        const std::string & text,
        const std::string & voice,
        float speed,
        StreamMode mode,
        RequestContext::AudioFormat format,
        int ogg_prebuffer_chunks = 0,
        const ChunkConfig & chunk_config_override = ChunkConfig{},
        bool has_chunk_config_override = false,
        const KokoroDiffusionOptions & diffusion = KokoroDiffusionOptions{},
        bool has_noise_seed = false,
        uint64_t noise_seed = 0,
        const std::string & style = std::string());

    /// Stop the worker thread. Does not wait — call join() for that.
    void stop();

    /// Wait for the worker thread to exit.
    void join();

    /// Get the next available request ID.
    uint32_t next_request_id();

private:
    void _worker_loop();
    void _finish(RequestContext & ctx, RequestContext::State state);

    Model & _model;
    std::atomic<uint32_t> _next_id{1};

    // Queue of requests to process (round-robin)
    std::deque<std::shared_ptr<RequestContext>> _pending;
    std::mutex _queue_mutex;
    std::condition_variable _queue_cv;

    std::function<void()> _on_output;

    std::thread _worker;
    std::atomic<bool> _running{false};
};

} // namespace kokopop
