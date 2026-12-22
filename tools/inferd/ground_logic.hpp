// Model-free GroundCascade logic for obuntu-inferd: crop geometry, answer parsing and the
// "(x, y)" answer grammar. Mirrors tools/training/actor/bench_industry.py, including Python's
// round-half-to-even, so both paths crop the same pixels.
#pragma once

#include "image_ops.hpp"

#include <cctype>
#include <cmath>
#include <optional>
#include <regex>
#include <string>
#include <vector>

namespace inferd {

struct Point {
    double x = 0.0;
    double y = 0.0;
    bool valid = false;
};

inline int py_round(double v) { return static_cast<int>(std::nearbyint(v)); }

inline Box crop_box_around(Point pt, int w, int h, int crop_w, int crop_h) {
    const int cw = std::min(w, crop_w), ch = std::min(h, crop_h);
    const int x0 = std::clamp(py_round(pt.x - cw / 2.0), 0, w - cw);
    const int y0 = std::clamp(py_round(pt.y - ch / 2.0), 0, h - ch);
    return {x0, y0, x0 + cw, y0 + ch};
}

inline bool needs_tight_refinement(Point p1, Point p2, Box b, int w, int h, double agree = 0.03, double edge = 0.15) {
    if (std::hypot((p2.x - p1.x) / std::max(1, w), (p2.y - p1.y) / std::max(1, h)) > agree) return true;
    const double rx = (p2.x - b.x0) / b.w(), ry = (p2.y - b.y0) / b.h();
    return (rx < edge && b.x0 > 0) || (rx > 1.0 - edge && b.x1 < w) ||
           (ry < edge && b.y0 > 0) || (ry > 1.0 - edge && b.y1 < h);
}

inline Point parse_point_1000(const std::string & text, int w, int h) {
    static const std::regex pt_re(R"(\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\))");
    static const std::regex xy_re(
        R"(['"]?x['"]?\s*[:=]\s*(-?\d+(?:\.\d+)?)[\s\S]*?['"]?y['"]?\s*[:=]\s*(-?\d+(?:\.\d+)?))");
    std::smatch m;
    if (!std::regex_search(text, m, pt_re) && !std::regex_search(text, m, xy_re)) return {};
    const double x = std::stod(m[1].str()), y = std::stod(m[2].str());
    if (x >= 0.0 && x <= 1.0 && y >= 0.0 && y <= 1.0) return {x * w, y * h, true};
    return {(x / 1000.0) * w, (y / 1000.0) * h, true};
}

// 1 yes, 0 no, -1 unclear
inline int parse_yes_no(const std::string & text) {
    std::string low;
    for (char c : text) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    const size_t start = low.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return -1;
    const std::string head = low.substr(start, 5);
    if (head.rfind("yes", 0) == 0 || head.rfind("true", 0) == 0) return 1;
    if (head.rfind("no", 0) == 0 || head.rfind("false", 0) == 0) return 0;
    return -1;
}

inline std::vector<Box> quadrant_tiles(int w, int h, double overlap = 0.15) {
    const int ox = py_round(w * overlap * 0.5), oy = py_round(h * overlap * 0.5);
    const int mx = w / 2, my = h / 2;
    return {
        {0, 0, std::min(w, mx + ox), std::min(h, my + oy)},
        {std::max(0, mx - ox), 0, w, std::min(h, my + oy)},
        {0, std::max(0, my - oy), std::min(w, mx + ox), h},
        {std::max(0, mx - ox), std::max(0, my - oy), w, h},
    };
}

// The answer is always "(X, Y)" with X and Y integers in 0..1000 and every character its own token.
// At most positions only one character is legal, so it needs no model step: a typical "(512, 384)"
// takes 5 decode steps instead of 11. Where the model would have written a legal answer anyway,
// restricting greedy choice to the legal characters cannot change that answer.
class PointGrammar {
public:
    // Characters allowed next; empty when the answer is complete.
    std::string allowed() const {
        const size_t n = out_.size();
        if (n == 0) return "(";
        const char last = out_.back();
        if (last == ')') return "";
        if (last == ',') return " ";
        const std::string num = number();
        const char close = second_ ? ')' : ',';
        if (num.empty()) return "0123456789";
        if (num == "0" || num == "1000") return std::string(1, close);
        if (num == "100") return std::string("0") + close;
        if (num.size() == 3) return std::string(1, close);
        return std::string("0123456789") + close;
    }
    // `p`: how sure the model was of this character among the legal ones (1 when it was forced).
    void push(char c, double p = 1.0) {
        if (c >= '0' && c <= '9' && number().size() < 2) axis_[second_] *= p;
        if (c == ',') second_ = true;
        out_.push_back(c);
    }
    // Probability of the first two digits of the less certain axis: "is the target in this 1% of the screen?"
    // The last digit is close to uniform even for perfect answers, so it carries no signal.
    double confidence() const { return std::min(axis_[0], axis_[1]); }
    const std::string & text() const { return out_; }

private:
    std::string number() const {
        const size_t p = out_.find_last_not_of("0123456789");
        return out_.substr(p + 1);
    }
    std::string out_;
    bool second_ = false;
    double axis_[2] = {1.0, 1.0};
};

}  // namespace inferd
