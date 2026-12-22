// Test driver: exposes the model-free parts of obuntu-inferd so Python can compare them with Pillow
// and bench_industry.py. Needs only a C++20 compiler.
#include "../ground_logic.hpp"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>

using namespace inferd;

int main(int argc, char ** argv) {
    const std::string op = argc > 1 ? argv[1] : "";
    auto arg = [&](int i) { return std::stod(argv[i]); };
    if (op == "resize" || op == "bench") {  // W H NW NH SIMD < rgb > rgb
        RgbImage im{std::stoi(argv[2]), std::stoi(argv[3]), {}};
        im.data.assign(std::istreambuf_iterator<char>(std::cin), {});
        if (im.data.size() != static_cast<size_t>(im.w) * im.h * 3) return 3;
        const int nw = std::stoi(argv[4]), nh = std::stoi(argv[5]);
        const bool simd = std::stoi(argv[6]) != 0;
        if (op == "resize") {
            const RgbImage out = resize_bicubic(im, nw, nh, simd);
            std::fwrite(out.data.data(), 1, out.data.size(), stdout);
            return 0;
        }
        double best = 1e9;
        for (int i = 0; i < 15; ++i) {
            const auto t = std::chrono::steady_clock::now();
            const RgbImage out = resize_bicubic(im, nw, nh, simd);
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        }
        std::printf("%.3f\n", best);
        return 0;
    }
    if (op == "thumb") {  // lines "W H EDGE"
        int w, h, e;
        while (std::cin >> w >> h >> e) {
            const auto [nw, nh] = thumbnail_size(w, h, e);
            std::printf("%d %d\n", nw, nh);
        }
        return 0;
    }
    if (op == "crop") {  // lines "PX PY W H CW CH"
        double px, py;
        int w, h, cw, ch;
        while (std::cin >> px >> py >> w >> h >> cw >> ch) {
            const Box b = crop_box_around({px, py, true}, w, h, cw, ch);
            std::printf("%d %d %d %d\n", b.x0, b.y0, b.x1, b.y1);
        }
        return 0;
    }
    if (op == "grammar") {  // walk TEXT: print, per position, the legal characters
        PointGrammar g;
        for (char c : std::string(argv[2])) {
            std::cout << g.allowed() << "\n";
            if (g.allowed().find(c) == std::string::npos) return 4;
            g.push(c, 0.5);
        }
        std::cout << "confidence=" << g.confidence() << "\ndone=" << g.allowed().empty() << "\n";
        return 0;
    }
    if (op == "parse") {
        const Point p = parse_point_1000(argv[2], static_cast<int>(arg(3)), static_cast<int>(arg(4)));
        std::printf("%d %.6f %.6f\n", p.valid, p.x, p.y);
        return 0;
    }
    return 2;
}
