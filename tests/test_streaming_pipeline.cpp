#include "test_helpers.h"
#include "streaming/streaming.h"
#include "http/synthesis_scheduler.h"
#include "stdio/stdio_stream.h"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// ---- Regression coverage for the two-stage streaming pipeline (G8) ----
//
// The pipeline kicks off chunk N+1's inference in a worker thread while
// the main thread post-processes / runs the callback for chunk N. These
// tests pin down four invariants the pipeline must preserve:
//
//   1. Callback receives chunks in monotonically increasing index order.
//   2. Every chunk in the plan produces a callback before is_done() flips.
//   3. Returning false from the callback stops streaming promptly (within
//      one chunk of lookahead).
//   4. join() completes even after early stop — no leaked threads.
//
// All tests run against the mock model so they finish in well under a
// second; the mock synth path is deterministic and produces non-empty audio.

namespace {

struct Capture {
    std::mutex mu;
    std::vector<int> indices;
    std::vector<size_t> sizes;
    bool keep_going = true;
    int  stop_after_index = -1;
};

bool record_callback(const float * data, size_t n_samples, int chunk_index, void * user_data) {
    auto * cap = static_cast<Capture *>(user_data);
    std::lock_guard<std::mutex> lk(cap->mu);
    cap->indices.push_back(chunk_index);
    cap->sizes.push_back(n_samples);
    (void)data;
    if (cap->stop_after_index >= 0 && chunk_index >= cap->stop_after_index) {
        return false;
    }
    return cap->keep_going;
}

std::unique_ptr<kokopop::Model> load_mock_model() {
    const std::string & gguf = shared_mock_gguf();
    kokopop_model_options options{};
    options.n_threads = 1;
    options.backend   = KOKOPOP_BACKEND_CPU;
    std::unique_ptr<kokopop::Model> model;
    std::string error;
    CHECK(kokopop::load_model_from_gguf(gguf, &options, model, error));
    REQUIRE(model != nullptr);
    return model;
}

} // namespace

TEST_CASE("streaming_pipeline_delivers_all_chunks_in_order") {
    auto model = load_mock_model();
    // A multi-sentence text guarantees several chunks under the default
    // adaptative chunker config — exercising the pipeline lookahead.
    const std::string text =
        "Premier chunk. Deuxième chunk. Troisième chunk. Quatrième chunk. Cinquième chunk.";

    Capture cap;
    auto handle = kokopop::stream_synthesize(
        *model, text, "af_heart", 1.0f, kokopop::StreamMode::Adaptative,
        record_callback, &cap);
    handle.join();

    REQUIRE_FALSE(cap.indices.empty());
    // Monotonically increasing — pipeline must not deliver chunk N+1 before N.
    for (size_t i = 1; i < cap.indices.size(); ++i) {
        CHECK_LT(cap.indices[i - 1], cap.indices[i]);
    }
    // Done flag must be set after join().
    CHECK(handle.is_done());
    // Every delivered chunk had some samples.
    for (size_t n : cap.sizes) CHECK_GT(n, 0u);
}

TEST_CASE("streaming_pipeline_stops_promptly_when_callback_returns_false") {
    auto model = load_mock_model();
    const std::string text =
        "Alpha. Beta. Gamma. Delta. Epsilon. Zeta. Eta. Theta. Iota. Kappa.";

    Capture cap;
    cap.stop_after_index = 1;  // stop after the second chunk's callback fires

    auto handle = kokopop::stream_synthesize(
        *model, text, "af_heart", 1.0f, kokopop::StreamMode::Adaptative,
        record_callback, &cap);
    handle.join();

    REQUIRE(cap.indices.size() >= 1u);
    // With a 1-slot lookahead the worker may have produced one extra chunk
    // before the stop flag was observed, so we allow at most one callback
    // beyond the requested stop index. Anything more means the pipeline
    // ignored the stop signal.
    const int last = cap.indices.back();
    CHECK_LE(last, cap.stop_after_index + 1);
    CHECK(handle.is_done());
}

TEST_CASE("streaming_pipeline_handles_single_chunk_text") {
    // Edge case: only one chunk → the worker is started once, the pipeline
    // never queues a lookahead. Must still produce exactly one callback and
    // tear down cleanly.
    auto model = load_mock_model();
    Capture cap;
    auto handle = kokopop::stream_synthesize(
        *model, "abc", "af_heart", 1.0f, kokopop::StreamMode::Adaptative,
        record_callback, &cap);
    handle.join();

    CHECK_EQ(cap.indices.size(), 1u);
    CHECK_EQ(cap.indices[0], 0);
    CHECK(handle.is_done());
}

TEST_CASE("streaming_pipeline_external_stop_is_honoured") {
    // The user can also stop via StreamHandle::stop() (independent of the
    // callback's return value). The worker must reap cleanly without
    // leaking threads or hanging.
    auto model = load_mock_model();
    const std::string text =
        "First. Second. Third. Fourth. Fifth. Sixth. Seventh. Eighth.";

    Capture cap;
    auto handle = kokopop::stream_synthesize(
        *model, text, "af_heart", 1.0f, kokopop::StreamMode::Adaptative,
        record_callback, &cap);
    handle.stop();
    handle.join();
    CHECK(handle.is_done());
    // Indices, if any, must still be in order.
    for (size_t i = 1; i < cap.indices.size(); ++i) {
        CHECK_LT(cap.indices[i - 1], cap.indices[i]);
    }
}

TEST_CASE("synthesis_scheduler_adaptative_delivers_chunks_in_order") {
    auto model = load_mock_model();
    kokopop::SynthesisScheduler scheduler(*model);
    auto ctx = scheduler.submit(
        "Bonjour, comment allez-vous ? Deuxième phrase pour vérifier la suite.",
        "af_heart", 1.0f, kokopop::StreamMode::Adaptative,
        kokopop::RequestContext::AudioFormat::PCM);

    std::vector<int> indices;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        kokopop::RequestContext::AudioChunk chunk;
        while (ctx->try_pop(chunk)) {
            indices.push_back(chunk.chunk_index);
            CHECK_GT(chunk.samples.size(), 0u);
        }
        auto state = ctx->state.load();
        if (state == kokopop::RequestContext::State::DONE ||
            state == kokopop::RequestContext::State::ERROR ||
            state == kokopop::RequestContext::State::CANCELLED) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    scheduler.stop();
    scheduler.join();

    CHECK_EQ(ctx->state.load(), kokopop::RequestContext::State::DONE);
    REQUIRE_FALSE(indices.empty());
    for (size_t i = 1; i < indices.size(); ++i) {
        CHECK_LT(indices[i - 1], indices[i]);
    }
}

TEST_CASE("synthesis_scheduler_stop_cannot_miss_the_worker") {
    // stop() used to notify without the queue mutex: a worker caught between
    // testing the running flag and sleeping slept forever, and join() hung.
    // Heap-allocated and stopped from a detached thread for the same reason
    // as http_server_stops_while_idle: a hang must fail, not block the run.
    const std::shared_ptr<kokopop::Model> model = load_mock_model();
    auto finished = std::make_shared<std::promise<void>>();
    std::future<void> done = finished->get_future();
    std::thread([model, finished] {
        for (int i = 0; i < 50000; ++i) {
            kokopop::SynthesisScheduler scheduler(*model);
            // Sweep the moment of the call across the worker's start-up.
            const auto until = std::chrono::steady_clock::now() +
                               std::chrono::nanoseconds(10 * (i % 2000));
            while (std::chrono::steady_clock::now() < until) {}
            scheduler.stop();
            scheduler.join();
        }
        finished->set_value();
    }).detach();
    CHECK(done.wait_for(std::chrono::seconds(20)) == std::future_status::ready);
}

TEST_CASE("stdio_streamer_stop_ends_the_session") {
    auto model = load_mock_model();
    const std::string path =
        (std::filesystem::temp_directory_path() / "kokopop_test_stdio_stop.wav").string();
    // Raw audio goes to stdout, so point that elsewhere for the duration.
    const auto wav_for = [&](const std::string & commands) {
        std::fflush(stdout);
        const int saved_stdout = ::dup(STDOUT_FILENO);
        const int null_fd = ::open("/dev/null", O_WRONLY);
        ::dup2(null_fd, STDOUT_FILENO);
        std::istringstream input(commands);
        std::streambuf * saved_cin = std::cin.rdbuf(input.rdbuf());
        std::cin.clear();
        {
            kokopop::StdioStreamer streamer(*model, "af_heart", 1.0f,
                                            kokopop::StreamMode::LongForm, path);
            streamer.run();
        }
        std::cin.rdbuf(saved_cin);
        ::dup2(saved_stdout, STDOUT_FILENO);
        ::close(saved_stdout);
        ::close(null_fd);
        std::ifstream file(path, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(file)), {});
        std::filesystem::remove(path);
        return bytes;
    };

    const std::string expected = wav_for(R"({"text":"One sentence. Another one.","flush":true})");
    REQUIRE(expected.size() > 44);
    // The text of the stop line counts once, with or without some buffered
    // before it, and nothing after that line is read.
    CHECK(wav_for("{\"text\":\"One sentence. \"}\n"
                  "{\"text\":\"Another one.\",\"stop\":true}\n"
                  "{\"text\":\"Not this.\",\"flush\":true}\n") == expected);
    CHECK(wav_for("{\"text\":\"One sentence. Another one.\",\"stop\":true}\n"
                  "{\"text\":\"Not this.\",\"flush\":true}\n") == expected);
}

TEST_CASE("incremental_streamer_stops_when_callback_returns_false") {
    auto model = load_mock_model();
    std::string text;
    for (int i = 0; i < 20; ++i) {
        text += "Alpha beta gamma delta epsilon zeta. ";
    }

    // Enough text for several chunks, or stopping would prove nothing.
    Capture all;
    kokopop::IncrementalStreamer whole(*model, "af_heart", 1.0f,
                                       kokopop::StreamMode::Adaptative, record_callback, &all);
    whole.feed_text(text);
    whole.flush();
    REQUIRE_GT(all.indices.size(), 2u);

    Capture cap;
    cap.stop_after_index = 0;
    kokopop::IncrementalStreamer streamer(*model, "af_heart", 1.0f,
                                          kokopop::StreamMode::Adaptative, record_callback, &cap);
    streamer.feed_text(text);
    streamer.flush();
    CHECK_EQ(cap.indices.size(), 1u);
}

// ---- Chunk joins ----

TEST_CASE("chunk_joins_play_every_sample_once") {
    // The end of a chunk used to be both returned and blended into the next
    // one: 25 ms of speech were heard twice wherever a sentence was split.
    constexpr int kRate = 1000;  // one sample per millisecond
    kokopop::ChunkConfig config;
    config.trim_silence = false;
    config.crossfade_ms = 25;
    config.sentence_pause_ms = 180;

    const std::vector<float> raw(100, 0.5f);
    kokopop::Chunk first;
    first.is_first = true;
    kokopop::Chunk last;
    last.is_last = true;

    SUBCASE("speech running on is crossfaded") {
        first.boundary_after = kokopop::Boundary::None;
        // The pause of a chunk says nothing about the join before it.
        last.boundary_after = kokopop::Boundary::Sentence;

        std::vector<float> held;
        auto out = kokopop::postprocess_and_crossfade(first, config, raw, held, kRate);
        CHECK_EQ(out.size(), 75u);
        CHECK_EQ(held.size(), 25u);
        const auto next = kokopop::postprocess_and_crossfade(last, config, raw, held, kRate);
        CHECK(held.empty());

        out.insert(out.end(), next.begin(), next.end());
        REQUIRE_EQ(out.size(), 175u);
        for (float v : out) CHECK_NEAR(v, 0.5f, 1e-6);
    }

    SUBCASE("a pause is neither lengthened nor faded") {
        first.boundary_after = kokopop::Boundary::Sentence;
        std::vector<float> held;
        const auto out = kokopop::postprocess_and_crossfade(first, config, raw, held, kRate);
        CHECK_EQ(out.size(), 280u);
        CHECK(held.empty());
        CHECK(kokopop::postprocess_and_crossfade(last, config, raw, held, kRate) == raw);
    }

    SUBCASE("a chunk shorter than the fade is not swallowed") {
        const std::vector<float> tiny(10, 0.5f);
        std::vector<float> held;
        CHECK(kokopop::postprocess_and_crossfade(first, config, tiny, held, kRate) == tiny);
        CHECK(held.empty());
    }
}
