#include "phonemizer.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <unordered_map>

#include <espeak-ng/speak_lib.h>

#include "synthesis/chunker/text_normalizer.h"
#include "synthesis/g2p/zh_g2p.h"
#include "core/utf8.h"

namespace kokopop {
namespace {

bool is_prosody_punctuation(std::string_view ch) {
    return ch == ";" || ch == ":" || ch == "," || ch == "." || ch == "!" ||
           ch == "?" || ch == "—" || ch == "…";
}

/// Is the punctuation at `pos` part of a number or a word ("3.14", "1,000",
/// "10:30", "example.com", "Mr. Smith") rather than a pause? eSpeak knows how to
/// read those, but only if it is handed the whole of them.
bool is_inside_token(const std::string & text, size_t pos) {
    const char c = text[pos];
    if ((c != '.' && c != ',' && c != ':') || pos == 0 || pos + 1 >= text.size()) {
        return false;
    }
    const unsigned char prev = static_cast<unsigned char>(text[pos - 1]);
    const unsigned char next = static_cast<unsigned char>(text[pos + 1]);
    if (std::isdigit(prev) && std::isdigit(next)) {
        return true;
    }
    if (c != '.') {
        return false;
    }
    // An abbreviation that closes the text also closes its sentence.
    return (std::isalnum(prev) && std::isalnum(next)) ||
           (is_abbreviation_dot(text, pos) &&
            text.find_first_not_of(" \t\r\n", pos + 1) != std::string::npos);
}

void append_part(std::string & out, const std::string & part) {
    if (part.empty()) {
        return;
    }
    if (!out.empty() && out.back() != ' ') {
        out.push_back(' ');
    }
    out += part;
}

/// Calls `on_clause(phonemes, terminator)` for every clause of `text`. The
/// caller holds the session mutex and has selected the voice.
///
/// eSpeak looks two characters ahead to find the end of a clause. When the text
/// ends there ("Mr. X"), it reports the input as consumed while the lookahead
/// is still sitting in a static, from where it would be spoken at the start of
/// the *next* utterance, whoever asks for it. Reading on from an empty string
/// hands it over here instead.
template <typename F>
void for_each_clause(const std::string & text, int phoneme_mode, F && on_clause) {
    int terminator = 0;
    const void * input = text.c_str();
    while (input != nullptr) {
        const char * part = espeak_TextToPhonemesWithTerminator(
            &input, espeakCHARS_UTF8, phoneme_mode, &terminator);
        if (part == nullptr) {
            break;
        }
        on_clause(part, terminator);
    }
    for (;;) {
        const void * drained = "";
        const char * part = espeak_TextToPhonemesWithTerminator(
            &drained, espeakCHARS_UTF8, phoneme_mode, &terminator);
        if (part == nullptr || *part == '\0') {
            break;
        }
        on_clause(part, terminator);
    }
}

void phonemize_fragment(const std::string & text, std::string & out) {
    if (text.empty()) {
        return;
    }
    for_each_clause(text, espeakPHONEMES_IPA,
                    [&out](const char * part, int) { append_part(out, part); });
}

// ─── Single-pass phoneme normalization ───────────────────────────────

struct Rule {
    std::string_view pattern;
    std::string_view replacement;
};

static const Rule common_rules[] = {
    // Diphthongs & affricates — longest first
    {"ɔɪ", "Y"},
    {"əʊ", "Q"},
    {"dʒ", "ʤ"},
    {"tʃ", "ʧ"},
    {"aɪ", "I"},
    {"aʊ", "W"},
    {"eɪ", "A"},
    {"oʊ", "O"},
    {"ts", "ʦ"},
    {"dz", "ʣ"},
    {"ss", "S"},
    {"«", "("},
    {"»", ")"},
    {"\n", " "},
    {"\r", " "},
    {"^", ""},
    {"-", ""},
};

static const Rule english_rules[] = {
    // Glottal + syllabic-n: pre-composed with later ʔ→t rule
    {"ʔˌn̩", "tn"},
    {"ʔn̩",   "tn"},
    {"ʲə", "jə"},
    // Syllabic consonants
    {"n̩", "ᵊn"},
    {"l̩", "ᵊl"},
    {"m̩", "ᵊm"},
    {"ʲo", "jo"},
    {"əl", "ᵊl"},
    // Single-char substitutions
    {"ɚ", "əɹ"},
    {"ɐ", "ə"},
    {"ɬ", "l"},
    {"ç", "k"},
    {"ɾ", "T"},
    {"ʔ", "t"},
    {"ʲ", ""},
    {"r", "ɹ"},
    {"x", "k"},
    {"o", "ɔ"},
};

static const Rule american_rules[] = {
    {"ɜːɹ", "ɜɹ"},
    {"ɜː",   "ɜɹ"},
    {"ɪə",   "iə"},
    {"ː",    ""},
};

static const Rule british_rules[] = {
    {"eə", "ɛː"},
    {"iə", "ɪə"},
};

static const Rule non_english_rules[] = {
    {"\xcc\xa9", ""},  // U+0329 combining vertical line below (syllabic marker)
    {"ʲ",        ""},  // palatalization marker
};

template <typename T, size_t N>
constexpr size_t countof(const T (&)[N]) {
    return N;
}

} // namespace

std::string normalize_espeak_phonemes(std::string ps, char normalization_lang) {
    // Select language-specific rule groups
    const Rule * lang_rules   = nullptr;
    size_t        lang_count  = 0;
    const Rule * dialect_rules = nullptr;
    size_t        dialect_count = 0;

    if (normalization_lang == 'a') {
        lang_rules   = english_rules;
        lang_count   = countof(english_rules);
        dialect_rules = american_rules;
        dialect_count = countof(american_rules);
    } else if (normalization_lang == 'b') {
        lang_rules   = english_rules;
        lang_count   = countof(english_rules);
        dialect_rules = british_rules;
        dialect_count = countof(british_rules);
    } else {
        lang_rules   = non_english_rules;
        lang_count   = countof(non_english_rules);
    }

    // ── Single-pass scan ──────────────────────────────────────────────
    std::string result;
    result.reserve(ps.size());

    const size_t common_count = countof(common_rules);

    for (size_t i = 0; i < ps.size();) {
        bool matched = false;

        // 1. Common rules (all languages)
        for (size_t j = 0; j < common_count; ++j) {
            const auto & rule = common_rules[j];
            const size_t len = rule.pattern.size();
            if (i + len <= ps.size() && ps.compare(i, len, rule.pattern) == 0) {
                result.append(rule.replacement);
                i += len;
                matched = true;
                break;
            }
        }

        // 2. Combining tilde removal (non-French only)
        if (!matched && normalization_lang != 'f') {
            const unsigned char tilde_hi = 0xcc, tilde_lo = 0x83;
            if (i + 1 < ps.size() &&
                static_cast<unsigned char>(ps[i])   == tilde_hi &&
                static_cast<unsigned char>(ps[i + 1]) == tilde_lo) {
                // U+0303 combining tilde — strip silently
                i += 2;
                matched = true;
            }
        }

        // 3. Language-specific rules
        if (!matched) {
            for (size_t j = 0; j < lang_count; ++j) {
                const auto & rule = lang_rules[j];
                const size_t len = rule.pattern.size();
                if (i + len <= ps.size() && ps.compare(i, len, rule.pattern) == 0) {
                    result.append(rule.replacement);
                    i += len;
                    matched = true;
                    break;
                }
            }
        }

        // 4. Dialect-specific rules (American / British)
        if (!matched && dialect_rules) {
            for (size_t j = 0; j < dialect_count; ++j) {
                const auto & rule = dialect_rules[j];
                const size_t len = rule.pattern.size();
                if (i + len <= ps.size() && ps.compare(i, len, rule.pattern) == 0) {
                    result.append(rule.replacement);
                    i += len;
                    matched = true;
                    break;
                }
            }
        }

        // 5. No rule matched — copy byte verbatim
        if (!matched) {
            result.push_back(ps[i++]);
        }
    }

    // ── Collapse whitespace + strip trailing space ────────────────────
    std::string collapsed;
    collapsed.reserve(result.size());
    bool prev_space = true;

    for (size_t i = 0; i < result.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(result[i]);
        if (c == ' ' || c == '\t') {
            if (!prev_space) {
                collapsed.push_back(' ');
            }
            prev_space = true;
        } else {
            collapsed.push_back(static_cast<char>(c));
            prev_space = false;
        }
    }

    while (!collapsed.empty() && collapsed.back() == ' ') {
        collapsed.pop_back();
    }

    return collapsed;
}

namespace {

/// espeak-ng initialisation, shared by every entry point in this file.
///
/// espeak's translator is a single global; `espeak_mutex` serialises voice
/// selection together with the clause loop that follows it, because a
/// concurrent voice change between two clauses would phonemize half an
/// utterance in the wrong language.
struct EspeakSession {
    std::mutex mutex;
    int init_result = 0;
};

EspeakSession & espeak_session() {
    static EspeakSession session;
    static std::once_flag once;
    std::call_once(once, [] {
        const char * data_path = nullptr;
#ifdef KOKOPOP_ESPEAK_BUILD_DATA_DIR
        // Respect explicit deployment paths, then prefer installed data over
        // the build tree. Both belong to the bundled library's pinned version.
        data_path = std::getenv("ESPEAK_DATA_PATH");
        if (data_path == nullptr || *data_path == '\0') {
            FILE * installed = std::fopen(KOKOPOP_ESPEAK_INSTALL_DATA_DIR "/phondata", "rb");
            if (installed != nullptr) {
                std::fclose(installed);
                data_path = KOKOPOP_ESPEAK_INSTALL_DATA_DIR;
            } else {
                data_path = KOKOPOP_ESPEAK_BUILD_DATA_DIR;
            }
        }
#endif
        session.init_result = espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, data_path,
                                                espeakINITIALIZE_DONT_EXIT);
    });
    return session;
}

} // namespace

bool espeak_phonemize_raw(const std::string & text,
                          const std::string & espeak_voice,
                          int phoneme_mode,
                          std::string & phonemes,
                          std::string & error) {
    phonemes.clear();
    if (text.empty()) {
        return true;
    }

    EspeakSession & session = espeak_session();
    if (session.init_result < 0) {
        error = "failed to initialize eSpeak-ng";
        return false;
    }

    std::lock_guard<std::mutex> lock(session.mutex);
    if (espeak_SetVoiceByName(espeak_voice.c_str()) != EE_OK) {
        error = "failed to select eSpeak-ng voice: " + espeak_voice;
        return false;
    }

    for_each_clause(text, phoneme_mode,
                    [&phonemes](const char * part, int) { append_part(phonemes, part); });
    return true;
}

bool espeak_phonemize_piper(const std::string & text,
                            const std::string & espeak_voice,
                            std::string & phonemes,
                            std::string & error) {
    phonemes.clear();
    size_t offset = 0;
    std::string_view ch;
    while (utf8_next(text, offset, ch)) {}
    if (offset != text.size() || text.find('\0') != std::string::npos) {
        error = "text is not valid UTF-8 or contains a NUL byte";
        return false;
    }
    EspeakSession & session = espeak_session();
    if (session.init_result < 0) {
        error = "failed to initialize eSpeak-ng";
        return false;
    }
    std::lock_guard<std::mutex> lock(session.mutex);
    if (espeak_SetVoiceByName(espeak_voice.c_str()) != EE_OK) {
        error = "failed to select eSpeak-ng voice: " + espeak_voice;
        return false;
    }

    for_each_clause(text, espeakPHONEMES_IPA, [&phonemes](const char * raw, int terminator) {
        // Piper removes nonempty parenthesized language flags from the IPA,
        // not from the source text. Do not discard an unmatched parenthesis.
        const std::string_view part(raw);
        for (size_t i = 0; i < part.size();) {
            if (part[i] == '(') {
                const size_t end = part.find(')', i + 1);
                if (end != std::string_view::npos && end > i + 1) {
                    i = end + 1;
                    continue;
                }
            }
            phonemes.push_back(part[i++]);
        }

        // eSpeak's clause ABI (translate.h): low 12 bits encode pause,
        // bits 12..14 intonation, bits 16..19 clause type. These constants
        // are not exposed by speak_lib.h. Match the six Piper terminators;
        // internal pauses and EOF must not invent punctuation.
        switch (terminator & 0x000fffff) {
        case 0x80028: phonemes += '.'; break;
        case 0x82028: phonemes += '?'; break;
        case 0x8302d: phonemes += '!'; break;
        case 0x41014: phonemes += ", "; break;
        case 0x4001e: phonemes += ": "; break;
        case 0x4101e: phonemes += "; "; break;
        }
    });
    if (phonemes.empty()) {
        error = "phonemization produced nothing for: " + text;
        return false;
    }
    return true;
}

bool phonemize_text(const std::string & text,
                    const std::string & espeak_voice,
                    char normalization_lang,
                    std::string & phonemes,
                    std::string & error) {
    const char lang = normalization_lang;

    // Route Mandarin (z) to pure C++ G2P — no eSpeak needed
    if (lang == 'z') {
        return g2p::zh::g2p_chinese(text, phonemes, error);
    }

    // All other languages: eSpeak-ng path. The session is shared with
    // `espeak_phonemize_raw()`: espeak's translator is one global, so a second
    // mutex here would let the two entry points select a voice concurrently
    // and phonemize an utterance in the wrong language.
    EspeakSession & session = espeak_session();
    if (session.init_result < 0) {
        error = "failed to initialize eSpeak-ng";
        return false;
    }

    std::string out;
    {
        std::lock_guard<std::mutex> lock(session.mutex);
        if (espeak_SetVoiceByName(espeak_voice.c_str()) != EE_OK) {
            error = "failed to select eSpeak-ng voice: " + espeak_voice;
            return false;
        }

        std::string fragment;
        fragment.reserve(text.size());
        size_t off = 0;
        while (off < text.size()) {
            const size_t start = off;
            unsigned char c = static_cast<unsigned char>(text[off]);
            size_t len = 1;
            if ((c & 0x80) != 0) {
                if      ((c & 0xE0) == 0xC0) len = 2;
                else if ((c & 0xF0) == 0xE0) len = 3;
                else if ((c & 0xF8) == 0xF0) len = 4;
            }
            if (start + len > text.size()) {
                len = 1;
            }

            std::string_view ch(text.data() + start, len);
            if (is_prosody_punctuation(ch) && !is_inside_token(text, start)) {
                const bool had_content = !fragment.empty();
                phonemize_fragment(fragment, out);
                fragment.clear();
                if (had_content) {
                    // Glue punctuation to the preceding phoneme (no leading space),
                    // matching Python kokoro's `həlˈO, wˈɜɹld.` shape. A leading
                    // space inflates the phoneme codepoint count (which drives
                    // voice-style row selection) and produces unstable model
                    // output for some sequences.
                    while (!out.empty() && out.back() == ' ') {
                        out.pop_back();
                    }
                    out.append(ch);
                }
            } else {
                fragment.append(ch);
            }
            off += len;
        }
        phonemize_fragment(fragment, out);
    }
    phonemes = normalize_espeak_phonemes(out, lang);
    return true;
}

} // namespace kokopop
