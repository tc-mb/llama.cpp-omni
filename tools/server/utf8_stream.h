#pragma once

#include <string>

inline bool utf8_cont(unsigned char c) {
    return (c & 0xC0) == 0x80;
}

// Stream-safe UTF-8: emit only complete code points, hold an incomplete trailing
// byte sequence in `pending` until the next fragment, and replace invalid bytes
// with U+FFFD. Prevents broken multi-byte chars when text is chunked over WS
// or SSE: a single token piece can end in the middle of a character.
inline std::string sanitize_utf8_stream(std::string & pending,
                                        const std::string & fragment,
                                        bool flush = false) {
    static const std::string replacement = "\xEF\xBF\xBD";
    std::string input = pending + fragment;
    pending.clear();

    std::string out;
    size_t i = 0;
    while (i < input.size()) {
        const unsigned char c = static_cast<unsigned char>(input[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            i++;
            continue;
        }

        int need = 0;
        if (c >= 0xC2 && c <= 0xDF) {
            need = 1;
        } else if (c >= 0xE0 && c <= 0xEF) {
            need = 2;
        } else if (c >= 0xF0 && c <= 0xF4) {
            need = 3;
        } else {
            out += replacement;
            i++;
            continue;
        }

        // Validate the bytes of the sequence that are already available so a
        // malformed prefix is replaced immediately instead of being kept in
        // pending (which would delay or drop the bytes after it on flush).
        bool ok = true;
        bool incomplete = false;
        for (int j = 1; j <= need; ++j) {
            if (i + (size_t) j >= input.size()) {
                incomplete = true;
                break;
            }
            const unsigned char b = static_cast<unsigned char>(input[i + j]);
            if (!utf8_cont(b)) {
                ok = false;
                break;
            }
            if (j == 1 && ((c == 0xE0 && b < 0xA0) || (c == 0xED && b >= 0xA0) ||
                           (c == 0xF0 && b < 0x90) || (c == 0xF4 && b >= 0x90))) {
                ok = false;
                break;
            }
        }

        if (!ok) {
            out += replacement;
            i++;
            continue;
        }

        if (incomplete) {
            pending = input.substr(i);
            break;
        }

        out.append(input, i, need + 1);
        i += need + 1;
    }

    if (flush && !pending.empty()) {
        out += replacement;
        pending.clear();
    }
    return out;
}
