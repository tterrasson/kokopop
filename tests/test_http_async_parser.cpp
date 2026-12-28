#include "http/async_http_parser.h"
#include "http/http_audio_stream_encoder.h"

#include <string>

#include <pthread.h>

namespace {

kokopop::AsyncHttpRequestParser make_parser() {
    return kokopop::AsyncHttpRequestParser(1024, 64);
}

kokopop::AsyncHttpParseResult feed(kokopop::AsyncHttpRequestParser & parser,
                                   const std::string & data) {
    parser.append(data.data(), data.size());
    return parser.next();
}

std::string body_string(const kokopop::HttpRequest & req) {
    return std::string(req.body.begin(), req.body.end());
}

} // namespace

TEST_CASE("async_http_parser fixed body split across reads") {
    auto parser = make_parser();
    auto result = feed(parser,
        "POST /tts HTTP/1.1\r\nHost: example\r\nContent-Length: 11\r\n\r\nhello");
    CHECK(result.status == kokopop::AsyncHttpParseResult::Status::NeedMore);

    result = feed(parser, " world");
    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Complete);
    CHECK(result.request.method == "POST");
    CHECK(result.request.path == "/tts");
    CHECK(result.keep_alive);
    CHECK(body_string(result.request) == "hello world");
}

TEST_CASE("async_http_parser accepts request line without headers") {
    auto parser = make_parser();
    auto result = feed(parser, "GET /health HTTP/1.0\r\n\r\n");

    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Complete);
    CHECK(result.request.method == "GET");
    CHECK(result.request.path == "/health");
    CHECK_FALSE(result.keep_alive);
}

TEST_CASE("async_http_parser chunked body one and many chunks") {
    auto parser = make_parser();
    auto result = feed(parser,
        "POST /tts HTTP/1.1\r\nHost: example\r\nTransfer-Encoding: chunked\r\n\r\n"
        "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n");

    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Complete);
    CHECK(result.keep_alive);
    CHECK(result.request.content_length == 11);
    CHECK(body_string(result.request) == "hello world");
}

TEST_CASE("async_http_parser chunked body split across reads") {
    auto parser = make_parser();
    auto result = feed(parser,
        "POST /tts HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
        "5\r\nhe");
    CHECK(result.status == kokopop::AsyncHttpParseResult::Status::NeedMore);

    result = feed(parser, "llo\r\n0\r\n\r\n");
    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Complete);
    CHECK(body_string(result.request) == "hello");
}

TEST_CASE("async_http_parser rejects malformed chunk size") {
    auto parser = make_parser();
    auto result = feed(parser,
        "POST /tts HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
        "nope\r\nhello\r\n0\r\n\r\n");

    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Error);
    CHECK(result.status_code == 400);
}

TEST_CASE("async_http_parser rejects missing chunk terminator") {
    auto parser = make_parser();
    auto result = feed(parser,
        "POST /tts HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
        "5\r\nhelloXX");

    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Error);
    CHECK(result.status_code == 400);
}

TEST_CASE("async_http_parser rejects oversized headers and bodies") {
    auto parser = make_parser();
    std::string req = "GET / HTTP/1.1\r\n";
    for (int i = 0; i < 110; ++i) {
        req += "X-Test-" + std::to_string(i) + ": value\r\n";
    }
    req += "\r\n";
    auto result = feed(parser, req);
    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Error);
    CHECK(result.status_code == 431);

    parser = make_parser();
    result = feed(parser,
        "POST /tts HTTP/1.1\r\nContent-Length: 65\r\n\r\n");
    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Error);
    CHECK(result.status_code == 413);

    parser = make_parser();
    result = feed(parser,
        "POST /tts HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
        "41\r\n");
    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Error);
    CHECK(result.status_code == 413);
}

TEST_CASE("async_http_parser rejects content length with transfer encoding") {
    auto parser = make_parser();
    auto result = feed(parser,
        "POST /tts HTTP/1.1\r\nContent-Length: 5\r\n"
        "Transfer-Encoding: chunked\r\n\r\n");

    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Error);
    CHECK(result.status_code == 400);
}

TEST_CASE("async_http_parser rejects invalid content length as bad request") {
    auto parser = make_parser();
    auto result = feed(parser,
        "POST /tts HTTP/1.1\r\nContent-Length: nope\r\n\r\n");

    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Error);
    CHECK(result.status_code == 400);
}

TEST_CASE("async_http_parser rejects ambiguous framing headers") {
    // Taking the last Content-Length while a proxy in front takes the first
    // one lets the body be read as a second request.
    for (const char * headers : {
             "Content-Length: 5\r\nContent-Length: 0\r\n",
             "Content-Length: +5\r\n",
             "Transfer-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n"}) {
        auto parser = make_parser();
        auto result = feed(parser, std::string("POST /tts HTTP/1.1\r\n") + headers +
                           "\r\nhello");
        CAPTURE(headers);
        REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Error);
        CHECK(result.status_code == 400);
    }
}

TEST_CASE("async_http_parser reads many tiny chunks in constant stack") {
    // One 64 KiB append of one-byte chunks used to recurse three frames per
    // chunk. Run it on the 512 KiB stack macOS gives a std::thread.
    pthread_attr_t attr;
    REQUIRE(pthread_attr_init(&attr) == 0);
    REQUIRE(pthread_attr_setstacksize(&attr, 512 * 1024) == 0);
    size_t body_size = 0;
    pthread_t thread;
    REQUIRE(pthread_create(&thread, &attr, [](void * out) -> void * {
        kokopop::AsyncHttpRequestParser parser(1024, 1 << 20);
        std::string data = "POST /tts HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
        for (int i = 0; i < 10000; ++i) data += "1\r\na\r\n";
        data += "0\r\n\r\n";
        *static_cast<size_t *>(out) = feed(parser, data).request.body.size();
        return nullptr;
    }, &body_size) == 0);
    pthread_join(thread, nullptr);
    pthread_attr_destroy(&attr);
    CHECK(body_size == 10000u);
}

TEST_CASE("async_http_parser keep alive and pipelined requests") {
    auto parser = make_parser();
    auto result = feed(parser,
        "GET /health HTTP/1.1\r\nHost: example\r\n\r\n"
        "GET /voices HTTP/1.1\r\nHost: example\r\nConnection: close\r\n\r\n");

    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Complete);
    CHECK(result.request.path == "/health");
    CHECK(result.keep_alive);

    result = parser.next();
    REQUIRE(result.status == kokopop::AsyncHttpParseResult::Status::Complete);
    CHECK(result.request.path == "/voices");
    CHECK_FALSE(result.keep_alive);
}

TEST_CASE("http_audio_stream_encoder reports opus capability consistently") {
#ifdef KOKOPOP_HAS_OPUS
    CHECK(kokopop::http_audio_format_available(
        kokopop::RequestContext::AudioFormat::OGG_OPUS));
#else
    CHECK_FALSE(kokopop::http_audio_format_available(
        kokopop::RequestContext::AudioFormat::OGG_OPUS));
#endif
    CHECK(kokopop::http_audio_format_available(
        kokopop::RequestContext::AudioFormat::PCM));
    CHECK(kokopop::http_audio_format_available(
        kokopop::RequestContext::AudioFormat::WAV));
}
