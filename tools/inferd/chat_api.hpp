// Model-free half of obuntu-inferd's OpenAI-compatible endpoint: request checks, the Qwen chat template,
// base64 and the guesses used to read repeated wording faster.
#pragma once

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace inferd {

// What the client asked for that this engine cannot do. Answered with HTTP 400, never ignored.
struct Unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ChatRequest {
    std::string before, after;       // templated text around the image (all of it in `before` without one)
    std::optional<std::string> image;  // encoded file bytes
    int max_tokens = 0;              // 0: up to the context size
    bool logprobs = false, stream = false;
};

inline std::string base64_decode(const std::string & in) {
    std::string out;
    out.reserve(in.size() / 4 * 3);
    uint32_t acc = 0;
    int bits = 0;
    for (const char ch : in) {
        int v;
        if (ch >= 'A' && ch <= 'Z') v = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') v = ch - 'a' + 26;
        else if (ch >= '0' && ch <= '9') v = ch - '0' + 52;
        else if (ch == '+') v = 62;
        else if (ch == '/') v = 63;
        else if (ch == '=') break;
        else if (ch == '\r' || ch == '\n') continue;
        else throw Unsupported("image is not valid base64");
        acc = (acc << 6) | static_cast<uint32_t>(v);
        if ((bits += 6) >= 8) out.push_back(static_cast<char>((acc >> (bits -= 8)) & 0xff));
    }
    return out;
}

inline ChatRequest parse_chat(const nlohmann::json & m) {
    using json = nlohmann::json;
    if (!m.is_object() || !m.contains("messages") || !m["messages"].is_array() || m["messages"].empty()) throw Unsupported("messages is required");
    const auto set = [&](const char * key) { return m.contains(key) && !m[key].is_null() && !(m[key].is_array() && m[key].empty()); };
    for (const char * key : {"tools", "functions", "stop", "grammar", "json_schema", "chat_template_kwargs"}) {
        if (set(key)) throw Unsupported(std::string(key) + " is not supported");
    }
    if (set("response_format") && m["response_format"].value("type", "text") != "text") throw Unsupported("response_format is not supported");
    if (set("n") && m["n"] != 1) throw Unsupported("n above 1 is not supported");

    ChatRequest r;
    for (const char * key : {"max_tokens", "max_completion_tokens"}) {
        if (set(key)) r.max_tokens = std::max(0, m[key].get<int>());
    }
    if (set("logprobs")) r.logprobs = m["logprobs"].get<bool>();
    if (set("stream")) r.stream = m["stream"].get<bool>();
    std::string * out = &r.before;
    const auto add_image = [&](const json & part) {
        const std::string url = part.at("image_url").is_string() ? part["image_url"].get<std::string>() : part["image_url"].at("url").get<std::string>();
        const size_t at = url.find(";base64,");
        // Only pictures that came with the request: this engine never opens files or addresses.
        if (url.rfind("data:image/", 0) != 0 || at == std::string::npos) throw Unsupported("image must be a base64 data URL");
        if (r.image) throw Unsupported("only one image per request is supported");
        r.image = base64_decode(url.substr(at + 8));
        out = &r.after;
    };
    for (const json & msg : m["messages"]) {
        const std::string role = msg.at("role").get<std::string>();
        if (role != "system" && role != "user" && role != "assistant") throw Unsupported("role " + role + " is not supported");
        *out += "<|im_start|>" + role + "\n";
        const json content = msg.value("content", json(""));
        if (content.is_string()) {
            *out += content.get<std::string>();
        } else if (content.is_array()) {
            for (const json & part : content) {
                const std::string type = part.at("type").get<std::string>();
                if (type == "text") *out += part.at("text").get<std::string>();
                else if (type == "image_url") add_image(part);
                else throw Unsupported("content type " + type + " is not supported");
            }
        }
        *out += "<|im_end|>\n";
    }
    *out += "<|im_start|>assistant\n";
    return r;
}

// Earlier answers often continue the way this one will ("action":"click","x": ...). Find where the last three
// tokens (or the whole answer while it is shorter) occurred before and return what followed.
template <class Token>
std::vector<Token> guess_next(const auto & past, const std::vector<Token> & out, size_t most) {
    const size_t n = std::min<size_t>(3, out.size());
    for (const std::vector<Token> & old : past) {
        for (size_t end = n; end < old.size(); ++end) {
            if (std::equal(out.end() - static_cast<std::ptrdiff_t>(n), out.end(), old.begin() + static_cast<std::ptrdiff_t>(end - n))) {
                const size_t stop = std::min(old.size(), end + most);
                return {old.begin() + static_cast<std::ptrdiff_t>(end), old.begin() + static_cast<std::ptrdiff_t>(stop)};
            }
            if (out.size() < 3) break;  // a short answer has only its start to match
        }
    }
    return {};
}

}  // namespace inferd
