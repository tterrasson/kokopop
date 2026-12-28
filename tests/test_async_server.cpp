#include "test_helpers.h"
#include "http/async_server.h"

#include <atomic>
#include <chrono>
#include <ctime>
#include <memory>
#include <string>
#include <thread>

// Runs in the same translation unit as test_http_server.cpp, whose
// find_free_port() and http_roundtrip() it shares. The mock model answers in
// microseconds, so these cover the server rather than the synthesis.

namespace {

std::string tts_request(const std::string & json, const std::string & headers = "") {
    return "POST /tts HTTP/1.1\r\nHost: localhost\r\n" + headers +
           "Content-Length: " + std::to_string(json.size()) + "\r\n\r\n" + json;
}

/// CPU seconds this process burns per second while it should be idle.
double idle_cpu_load(int ms) {
    const std::clock_t start = std::clock();
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    return static_cast<double>(std::clock() - start) / CLOCKS_PER_SEC * 1000.0 / ms;
}

int connect_to(int port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    REQUIRE(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    REQUIRE(connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
    return fd;
}

void send_all(int fd, const std::string & data) {
    REQUIRE(::send(fd, data.data(), data.size(), 0) == static_cast<ssize_t>(data.size()));
}

} // namespace

TEST_CASE("synthesis_scheduler_sleeps_while_the_client_is_slow") {
    const std::shared_ptr<kokopop::Model> model = load_mock_model();
    kokopop::SynthesisScheduler scheduler(*model);
    std::string text;
    for (int i = 0; i < 200; ++i) text += "This sentence is long enough to matter. ";
    auto ctx = scheduler.submit(text, "af_heart", 1.0f, kokopop::StreamMode::LongForm,
                                kokopop::RequestContext::AudioFormat::PCM);
    for (int i = 0; i < 500 && ctx->output_has_room(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    REQUIRE_FALSE(ctx->output_has_room());
    CHECK(idle_cpu_load(300) < 0.3);

    // Making room gets it going again.
    const int before = ctx->chunks_completed.load();
    kokopop::RequestContext::AudioChunk chunk;
    REQUIRE(ctx->try_pop(chunk));
    for (int i = 0; i < 500 && ctx->chunks_completed.load() == before; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(ctx->chunks_completed.load() > before);
}

TEST_CASE("async_server_honours_every_first_chunk_target") {
    // 100 is also the ChunkConfig default, which used to read as "not set".
    const std::shared_ptr<kokopop::Model> model = load_mock_model();
    kokopop::SynthesisScheduler scheduler(*model);
    kokopop::AsyncHttpServer server;
    server.set_model(model.get());
    server.set_scheduler(scheduler);
    const int port = find_free_port();
    REQUIRE(server.start("127.0.0.1", port));

    std::string text;
    for (int i = 0; i < 30; ++i) text += "This sentence is long enough to matter. ";
    // Size line of the first HTTP chunk, which carries the first audio chunk.
    const auto first_chunk = [&](const std::string & option) {
        const std::string response = http_roundtrip(port, tts_request(
            "{\"voice\":\"af_heart\",\"mode\":\"adaptative\"," + option +
            "\"text\":\"" + text + "\"}"));
        REQUIRE(response.find("HTTP/1.1 200") == 0);
        const size_t body = response.find("\r\n\r\n") + 4;
        return response.substr(body, response.find("\r\n", body) - body);
    };
    const std::string at_101 = first_chunk("\"first_chunk_target_tokens\":101,");
    REQUIRE(at_101 != first_chunk(""));
    CHECK_EQ(first_chunk("\"first_chunk_target_tokens\":100,"), at_101);
}

TEST_CASE("async_server_sleeps_until_the_next_chunk") {
    const std::shared_ptr<kokopop::Model> model = load_mock_model();
    kokopop::SynthesisScheduler scheduler(*model);
    kokopop::AsyncHttpServer server;
    server.set_model(model.get());
    server.set_scheduler(scheduler);
    const int port = find_free_port();
    REQUIRE(server.start("127.0.0.1", port));

    const std::string response = http_roundtrip(
        port, tts_request(R"({"text":"Hello there.","voice":"af_heart"})"));
    CHECK(response.find("HTTP/1.1 200") == 0);
    CHECK(response.size() > 1000);
    CHECK(response.substr(response.size() - 5) == "0\r\n\r\n");

    // With its worker gone the next request stays open, waiting for audio.
    scheduler.stop();
    scheduler.join();
    const int fd = connect_to(port);
    send_all(fd, tts_request(R"({"text":"Hello there.","voice":"af_heart"})"));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    CHECK(idle_cpu_load(300) < 0.3);
    ::close(fd);
    server.stop();
    server.join();
}

TEST_CASE("async_server_accepts_the_documented_format_names") {
    const std::shared_ptr<kokopop::Model> model = load_mock_model();
    kokopop::SynthesisScheduler scheduler(*model);
    kokopop::AsyncHttpServer server;
    server.set_model(model.get());
    server.set_scheduler(scheduler);
    const int port = find_free_port();
    REQUIRE(server.start("127.0.0.1", port));
    for (const char * format : {"pcm", "wav"}) {
        const std::string response = http_roundtrip(
            port, tts_request(std::string(R"({"text":"Hello.","voice":"af_heart","format":")") +
                              format + "\"}"));
        CAPTURE(format);
        CHECK(response.find("HTTP/1.1 200") == 0);
        CHECK(response.size() > 1000);
    }
    server.stop();
    server.join();
}

TEST_CASE("async_server_reports_a_synthesis_failure") {
    // The head used to go out before any synthesis, so a request that failed
    // outright still read as a complete, empty 200.
    const std::shared_ptr<kokopop::Model> model = load_mock_model();
    kokopop::SynthesisScheduler scheduler(*model);
    kokopop::AsyncHttpServer server;
    server.set_model(model.get());
    server.set_scheduler(scheduler);
    const int port = find_free_port();
    REQUIRE(server.start("127.0.0.1", port));
    for (const char * format : {"pcm", "wav"}) {
        const std::string response = http_roundtrip(
            port, tts_request(std::string(R"({"text":"Hello.","voice":"nobody","format":")") +
                              format + "\"}"));
        CAPTURE(response);
        CHECK(response.find("HTTP/1.1 500") == 0);
        CHECK(response.find("nobody") != std::string::npos);
    }
    server.stop();
    server.join();
}

TEST_CASE("async_server_sends_a_large_body_intact") {
    // Far more than a socket buffer, so it takes many partial writes.
    std::vector<char> body(8 << 20);
    for (size_t i = 0; i < body.size(); ++i) body[i] = static_cast<char>(i * 2654435761u >> 24);
    kokopop::AsyncHttpServer server;
    server.route("/big", [&](kokopop::HttpRequest &, kokopop::HttpResponse & res) {
        res.body.assign(body.begin(), body.end());
        return false;
    });
    const int port = find_free_port();
    REQUIRE(server.start("127.0.0.1", port));
    const std::string response = http_roundtrip(port, "GET /big HTTP/1.1\r\n\r\n");
    const size_t head = response.find("\r\n\r\n");
    REQUIRE(head != std::string::npos);
    REQUIRE(response.size() - head - 4 == body.size());
    CHECK(std::equal(body.begin(), body.end(), response.begin() + static_cast<ptrdiff_t>(head) + 4));
    server.stop();
    server.join();
}

TEST_CASE("async_server_does_not_unload_the_model_under_a_handler") {
    // /health and /voices read the model the idle thread frees.
    std::atomic<bool> unloading{false};
    std::atomic<bool> unloaded{false};
    std::atomic<bool> overlapped{false};
    kokopop::AsyncHttpServer server;
    server.set_idle_unload(1, [] { return true; }, [&] {
        unloading = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        unloading = false;
        unloaded = true;
    });
    server.route("/health", [&](kokopop::HttpRequest &, kokopop::HttpResponse & res) {
        if (unloading) overlapped = true;
        res.set_json_string("{}");
        return true;
    });
    const int port = find_free_port();
    REQUIRE(server.start("127.0.0.1", port));
    for (int i = 0; i < 500 && !unloaded; ++i) {
        http_roundtrip(port, "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(unloaded);
    CHECK_FALSE(overlapped);
    server.stop();
    server.join();
}

TEST_CASE("async_server_stops_promptly_and_frees_its_port") {
    const int port = find_free_port();
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) {
        kokopop::AsyncHttpServer server;
        server.set_idle_unload(3600, [] { return true; }, [] {});
        REQUIRE(server.start("127.0.0.1", port));
        server.stop();
        server.join();
    }
    // Each used to last until the 100 ms poll() timeout.
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(1));
}
