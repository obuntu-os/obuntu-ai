// Test driver for chat_api.hpp. Needs nlohmann/json (llama.cpp ships it under vendor/).
#include "../chat_api.hpp"

#include <iostream>
#include <iterator>

int main(int argc, char ** argv) {
    const std::string op = argc > 1 ? argv[1] : "";
    const nlohmann::json in = nlohmann::json::parse(std::string(std::istreambuf_iterator<char>(std::cin), {}));
    nlohmann::json out = nlohmann::json::array();
    for (const auto & item : in) {
        if (op == "guess") {
            out.push_back(inferd::guess_next(item["past"].get<std::vector<std::vector<int>>>(), item["out"].get<std::vector<int>>(), item["most"].get<size_t>()));
            continue;
        }
        try {
            const auto r = inferd::parse_chat(item);
            out.push_back({{"before", r.before}, {"after", r.after}, {"has_image", r.image.has_value()}, {"max_tokens", r.max_tokens},
                           {"image", r.image ? std::vector<uint8_t>(r.image->begin(), r.image->end()) : std::vector<uint8_t>{}},
                           {"logprobs", r.logprobs}, {"stream", r.stream}});
        } catch (const std::exception & e) {
            out.push_back({{"error", e.what()}});
        }
    }
    std::cout << out.dump();
}
