// obuntu-inferd: Zero-Copy Native C++20 Inference & GroundCascade Engine for Obuntu.
//
// Directly embeds libllama + libmtmd (CUDA FlashAttention + q8_0 KV cache + AVX-VNNI/NEON CPU)
// with zero HTTP/base64/PNG round-trip overhead:
//   - Accepts raw RGB24 desktop framebuffers over a Unix-domain socket (or CLI benchmark mode)
//   - Pins the static system prompt prefix permanently in GPU KV cache via llama_memory_seq_rm
//   - Executes in-memory native C++ GroundCascade (global -> 1024px crop -> 512px tight crop
//     -> 448px crosshair self-verification -> 2x2 overlapping 4K tile scan)
//   - 100% compatible with standard GGUF + mmproj open-weight models.

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Point {
    double x = 0.0;
    double y = 0.0;
    bool valid = false;
};

struct Box {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int w() const { return std::max(1, x1 - x0); }
    int h() const { return std::max(1, y1 - y0); }
};

struct RgbImage {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> data; // w * h * 3 RGB24
};

// Fast nearest/box downscale for full-screen Stage-1 pass (keeps aspect ratio within max_edge).
RgbImage downscale_rgb(const RgbImage & src, int max_edge) {
    if (std::max(src.w, src.h) <= max_edge) {
        return src;
    }
    double scale = static_cast<double>(max_edge) / static_cast<double>(std::max(src.w, src.h));
    int nw = std::max(16, static_cast<int>(std::round(src.w * scale)));
    int nh = std::max(16, static_cast<int>(std::round(src.h * scale)));
    RgbImage dst{nw, nh, std::vector<uint8_t>(static_cast<size_t>(nw) * nh * 3)};
    double sx = static_cast<double>(src.w) / nw;
    double sy = static_cast<double>(src.h) / nh;
    for (int y = 0; y < nh; ++y) {
        int oy = std::min(src.h - 1, static_cast<int>(y * sy));
        const uint8_t * srow = src.data.data() + static_cast<size_t>(oy) * src.w * 3;
        uint8_t * drow = dst.data.data() + static_cast<size_t>(y) * nw * 3;
        for (int x = 0; x < nw; ++x) {
            int ox = std::min(src.w - 1, static_cast<int>(x * sx));
            const uint8_t * sp = srow + ox * 3;
            uint8_t * dp = drow + x * 3;
            dp[0] = sp[0];
            dp[1] = sp[1];
            dp[2] = sp[2];
        }
    }
    return dst;
}

Box crop_box_around(Point pt, int w, int h, int crop_w, int crop_h) {
    int cw = std::min(w, crop_w);
    int ch = std::min(h, crop_h);
    int x0 = std::clamp(static_cast<int>(std::round(pt.x - cw * 0.5)), 0, w - cw);
    int y0 = std::clamp(static_cast<int>(std::round(pt.y - ch * 0.5)), 0, h - ch);
    return {x0, y0, x0 + cw, y0 + ch};
}

RgbImage crop_rgb(const RgbImage & src, Box b) {
    int cw = b.w(), ch = b.h();
    RgbImage dst{cw, ch, std::vector<uint8_t>(static_cast<size_t>(cw) * ch * 3)};
    for (int y = 0; y < ch; ++y) {
        const uint8_t * srow = src.data.data() + (static_cast<size_t>(b.y0 + y) * src.w + b.x0) * 3;
        uint8_t * drow = dst.data.data() + static_cast<size_t>(y) * cw * 3;
        std::memcpy(drow, srow, static_cast<size_t>(cw) * 3);
    }
    return dst;
}

void set_px(RgbImage & im, int x, int y, uint8_t r, uint8_t g, uint8_t b) {
    if (x < 0 || y < 0 || x >= im.w || y >= im.h) return;
    uint8_t * p = im.data.data() + (static_cast<size_t>(y) * im.w + x) * 3;
    p[0] = r; p[1] = g; p[2] = b;
}

RgbImage draw_crosshair_crop(const RgbImage & src, Point pt, int size = 448) {
    Box b = crop_box_around(pt, src.w, src.h, size, size);
    RgbImage crop = crop_rgb(src, b);
    int lx = static_cast<int>(std::round(pt.x - b.x0));
    int ly = static_cast<int>(std::round(pt.y - b.y0));
    auto draw_ring_and_arms = [&](int thick, uint8_t r, uint8_t g, uint8_t bl) {
        const int rad = 14;
        for (int dy = -rad - thick; dy <= rad + thick; ++dy) {
            for (int dx = -rad - thick; dx <= rad + thick; ++dx) {
                double d = std::hypot(dx, dy);
                if (std::abs(d - rad) <= thick * 0.6) {
                    set_px(crop, lx + dx, ly + dy, r, g, bl);
                }
            }
        }
        for (int t = -thick / 2; t <= thick / 2; ++t) {
            for (int d = 6; d <= 24; ++d) {
                set_px(crop, lx - d, ly + t, r, g, bl);
                set_px(crop, lx + d, ly + t, r, g, bl);
                set_px(crop, lx + t, ly - d, r, g, bl);
                set_px(crop, lx + t, ly + d, r, g, bl);
            }
        }
    };
    draw_ring_and_arms(3, 255, 255, 255);
    draw_ring_and_arms(1, 255, 40, 40);
    return crop;
}

std::vector<Box> quadrant_tiles(int w, int h, double overlap = 0.15) {
    int ov_x = static_cast<int>(std::round(w * overlap * 0.5));
    int ov_y = static_cast<int>(std::round(h * overlap * 0.5));
    int mx = w / 2, my = h / 2;
    return {
        {0, 0, std::min(w, mx + ov_x), std::min(h, my + ov_y)},
        {std::max(0, mx - ov_x), 0, w, std::min(h, my + ov_y)},
        {0, std::max(0, my - ov_y), std::min(w, mx + ov_x), h},
        {std::max(0, mx - ov_x), std::max(0, my - ov_y), w, h},
    };
}

bool needs_tight_refinement(Point p1, Point p2, Box b, int w, int h, double agree_thresh = 0.03) {
    double dist = std::hypot((p2.x - p1.x) / std::max(1, w), (p2.y - p1.y) / std::max(1, h));
    if (dist > agree_thresh) return true;
    double rx = (p2.x - b.x0) / b.w();
    double ry = (p2.y - b.y0) / b.h();
    return (rx < 0.15 && b.x0 > 0) || (rx > 0.85 && b.x1 < w) ||
           (ry < 0.15 && b.y0 > 0) || (ry > 0.85 && b.y1 < h);
}

Point parse_point_1000(const std::string & text, int w, int h) {
    static const std::regex pt_re(R"(\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\))");
    static const std::regex xy_re(R"(['"]?x['"]?\s*[:=]\s*(-?\d+(?:\.\d+)?).*?['"]?y['"]?\s*[:=]\s*(-?\d+(?:\.\d+)?))");
    std::smatch m;
    if (!std::regex_search(text, m, pt_re) && !std::regex_search(text, m, xy_re)) {
        return {};
    }
    double x = std::stod(m[1].str());
    double y = std::stod(m[2].str());
    if (x >= 0.0 && x <= 1.0 && y >= 0.0 && y <= 1.0) {
        return {x * w, y * h, true};
    }
    return {(x / 1000.0) * w, (y / 1000.0) * h, true};
}

int parse_yes_no(const std::string & text) {
    std::string low;
    low.reserve(text.size());
    for (char c : text) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    size_t start = low.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return -1;
    std::string head = low.substr(start, 6);
    if (head.rfind("yes", 0) == 0 || head.rfind("true", 0) == 0) return 1;
    if (head.rfind("no", 0) == 0 || head.rfind("false", 0) == 0) return 0;
    return -1;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

std::optional<std::string> extract_json_str(const std::string & js, const std::string & key) {
    std::string pat = "\"" + key + "\"";
    auto p = js.find(pat);
    if (p == std::string::npos) return std::nullopt;
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return std::nullopt;
    p = js.find('"', p + 1);
    if (p == std::string::npos) return std::nullopt;
    std::string out;
    for (size_t i = p + 1; i < js.size(); ++i) {
        if (js[i] == '\\' && i + 1 < js.size()) {
            char nxt = js[++i];
            if (nxt == 'n') out.push_back('\n');
            else out.push_back(nxt);
        } else if (js[i] == '"') {
            return out;
        } else {
            out.push_back(js[i]);
        }
    }
    return std::nullopt;
}

int extract_json_int(const std::string & js, const std::string & key, int def_val) {
    std::string pat = "\"" + key + "\"";
    auto p = js.find(pat);
    if (p == std::string::npos) return def_val;
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return def_val;
    char * endp = nullptr;
    long v = std::strtol(js.c_str() + p + 1, &endp, 10);
    return endp == js.c_str() + p + 1 ? def_val : static_cast<int>(v);
}

class ObuntuInferEngine {
public:
    bool init(const std::string & model_path, const std::string & mmproj_path,
              int n_gpu_layers, int n_ctx, int n_threads, int image_min_tokens) {
        ggml_backend_load_all();
        if (const char * bdir = std::getenv("OBUNTU_BACKEND_DIR"); bdir && *bdir) {
            ggml_backend_load_all_from_path(bdir);
        } else {
            ggml_backend_load_all_from_path(OBUNTU_DEFAULT_BACKEND_DIR);
        }
        llama_backend_init();

        auto mparams = llama_model_default_params();
        mparams.n_gpu_layers = n_gpu_layers;
        model_ = llama_model_load_from_file(model_path.c_str(), mparams);
        if (!model_) {
            std::cerr << "[obuntu-inferd] failed to load model: " << model_path << "\n";
            return false;
        }
        vocab_ = llama_model_get_vocab(model_);

        auto cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(n_ctx);
        cparams.n_batch = 1024;
        cparams.n_ubatch = 512;
        cparams.n_threads = n_threads;
        cparams.n_threads_batch = n_threads;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;

        ctx_ = llama_init_from_model(model_, cparams);
        if (!ctx_) {
            std::cerr << "[obuntu-inferd] failed to create llama_context\n";
            return false;
        }

        if (!mmproj_path.empty()) {
            auto mp = mtmd_context_params_default();
            mp.use_gpu = (n_gpu_layers > 0);
            mp.n_threads = n_threads;
            mp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            mp.image_min_tokens = image_min_tokens;
            mp.warmup = true;
            mp.print_timings = false;
            mtmd_ = mtmd_init_from_file(mmproj_path.c_str(), model_, mp);
            if (!mtmd_) {
                std::cerr << "[obuntu-inferd] failed to load mmproj: " << mmproj_path << "\n";
                return false;
            }
        }

        auto sparams = llama_sampler_chain_default_params();
        sampler_ = llama_sampler_chain_init(sparams);
        llama_sampler_chain_add(sampler_, llama_sampler_init_greedy());

        // Pre-fill & permanently pin the static Qwen3-VL system prefix in KV cache!
        pin_system_prefix("<|im_start|>system\nYou are a precise Obuntu Linux GUI grounding agent.<|im_end|>\n");
        return true;
    }

    ~ObuntuInferEngine() {
        if (sampler_) llama_sampler_free(sampler_);
        if (mtmd_) mtmd_free(mtmd_);
        if (ctx_) llama_free(ctx_);
        if (model_) llama_model_free(model_);
        llama_backend_free();
    }

    std::string infer_vision(const RgbImage & img, const std::string & user_text, int max_tokens = 40) {
        // Keep pinned system prefix [0 .. sys_prefix_pos_), evict only previous turn KV!
        llama_memory_seq_rm(llama_get_memory(ctx_), 0, sys_prefix_pos_, -1);

        std::string marker = mtmd_default_marker();
        std::string prompt = "<|im_start|>user\n" + marker + "\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n";

        mtmd_bitmap * bmp = mtmd_bitmap_init(static_cast<uint32_t>(img.w), static_cast<uint32_t>(img.h), img.data.data());
        if (!bmp) return "";

        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        mtmd_input_text inp{};
        inp.text = prompt.c_str();
        inp.text_len = prompt.size();
        inp.add_special = (sys_prefix_pos_ == 0);
        inp.parse_special = true;

        const mtmd_bitmap * bmps[1] = {bmp};
        int32_t tok_rc = mtmd_tokenize(mtmd_, chunks, &inp, bmps, 1);
        mtmd_bitmap_free(bmp);
        if (tok_rc != 0) {
            mtmd_input_chunks_free(chunks);
            return "";
        }

        llama_pos n_past = sys_prefix_pos_;
        int32_t eval_rc = mtmd_helper_eval_chunks(mtmd_, ctx_, chunks, n_past, 0, 512, true, &n_past);
        mtmd_input_chunks_free(chunks);
        if (eval_rc != 0) return "";

        std::string out;
        out.reserve(128);
        llama_sampler_reset(sampler_);

        for (int i = 0; i < max_tokens; ++i) {
            llama_token tok = llama_sampler_sample(sampler_, ctx_, -1);
            if (llama_vocab_is_eog(vocab_, tok)) break;
            char piece[256];
            int n = llama_token_to_piece(vocab_, tok, piece, sizeof(piece), 0, false);
            if (n > 0) out.append(piece, static_cast<size_t>(n));
            if (out.find(')') != std::string::npos && out.find('(') != std::string::npos) {
                break; // Early stop immediately after closing coordinate paren!
            }
            llama_batch b = llama_batch_get_one(&tok, 1);
            if (llama_decode(ctx_, b) != 0) break;
        }
        return out;
    }

    struct GroundResult {
        Point pt;
        int stages = 1;
        bool tile_rescued = false;
        double ms = 0.0;
        std::string raw;
    };

    GroundResult ground_cascade(const RgbImage & full_rgb, const std::string & instr,
                                int crop_zoom = 1024, int cascade_tight = 512,
                                bool verify_tile = false) {
        auto t0 = Clock::now();
        GroundResult res;
        const std::string prompt =
            "You are a GUI agent. Locate the screen element for this instruction and answer only "
            "with its click point as (x, y) in relative coordinates from 0 to 1000.\nInstruction: " + instr;

        RgbImage s1_im = downscale_rgb(full_rgb, 1536);
        res.raw = infer_vision(s1_im, prompt, 36);
        Point pt = parse_point_1000(res.raw, full_rgb.w, full_rgb.h);

        if (pt.valid && crop_zoom > 0 && std::max(full_rgb.w, full_rgb.h) >= static_cast<int>(crop_zoom * 1.4)) {
            Point p1 = pt;
            Box b2 = crop_box_around(p1, full_rgb.w, full_rgb.h, crop_zoom, static_cast<int>(crop_zoom * 0.65));
            RgbImage c2 = crop_rgb(full_rgb, b2);
            std::string r2 = infer_vision(c2, prompt, 36);
            res.stages = 2;
            Point pt2 = parse_point_1000(r2, b2.w(), b2.h());
            if (pt2.valid) {
                Point p2{b2.x0 + pt2.x, b2.y0 + pt2.y, true};
                pt = p2;
                res.raw = r2;
                if (cascade_tight > 0 && needs_tight_refinement(p1, p2, b2, full_rgb.w, full_rgb.h)) {
                    Box b3 = crop_box_around(p2, full_rgb.w, full_rgb.h, cascade_tight, static_cast<int>(cascade_tight * 0.65));
                    RgbImage c3 = crop_rgb(full_rgb, b3);
                    std::string r3 = infer_vision(c3, prompt, 36);
                    res.stages = 3;
                    Point pt3 = parse_point_1000(r3, b3.w(), b3.h());
                    if (pt3.valid) {
                        pt = {b3.x0 + pt3.x, b3.y0 + pt3.y, true};
                        res.raw = r3;
                    }
                }
            }
        }

        if (verify_tile && pt.valid && std::max(full_rgb.w, full_rgb.h) >= 1600) {
            const std::string v_prompt =
                "Look at the red crosshair in this zoomed desktop screenshot. "
                "Is the center of the red crosshair pointing directly at the UI element for: " + instr +
                "\nAnswer ONLY YES or NO.";
            RgbImage v_im = draw_crosshair_crop(full_rgb, pt, 448);
            std::string v_rep = infer_vision(v_im, v_prompt, 8);
            if (parse_yes_no(v_rep) == 0) {
                const std::string t_prompt =
                    "You are a GUI agent inspecting one zoomed quadrant of a desktop screen. "
                    "If the UI element for the instruction below is clearly visible in this quadrant, "
                    "answer ONLY with its click point as (x, y) from 0 to 1000. "
                    "If the element is NOT in this quadrant, answer ONLY: NONE\nInstruction: " + instr;
                for (const Box & qb : quadrant_tiles(full_rgb.w, full_rgb.h, 0.15)) {
                    RgbImage q_im = downscale_rgb(crop_rgb(full_rgb, qb), 1536);
                    std::string q_rep = infer_vision(q_im, t_prompt, 24);
                    if (q_rep.find("NONE") != std::string::npos || q_rep.find("none") != std::string::npos) continue;
                    Point qp = parse_point_1000(q_rep, qb.w(), qb.h());
                    if (!qp.valid) continue;
                    Point cand{qb.x0 + qp.x, qb.y0 + qp.y, true};
                    RgbImage cv = draw_crosshair_crop(full_rgb, cand, 448);
                    if (parse_yes_no(infer_vision(cv, v_prompt, 8)) == 1) {
                        Box rb = crop_box_around(cand, full_rgb.w, full_rgb.h, 512, 332);
                        Point rp = parse_point_1000(infer_vision(crop_rgb(full_rgb, rb), prompt, 36), rb.w(), rb.h());
                        pt = rp.valid ? Point{rb.x0 + rp.x, rb.y0 + rp.y, true} : cand;
                        res.tile_rescued = true;
                        res.stages = 4;
                        break;
                    }
                }
            }
        }

        res.pt = pt;
        res.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }

    llama_pos pinned_prefix_tokens() const { return sys_prefix_pos_; }

private:
    void pin_system_prefix(const std::string & sys_text) {
        std::vector<llama_token> toks(sys_text.size() + 16);
        int n = llama_tokenize(vocab_, sys_text.c_str(), static_cast<int32_t>(sys_text.size()),
                               toks.data(), static_cast<int32_t>(toks.size()), true, true);
        if (n <= 0) return;
        toks.resize(static_cast<size_t>(n));
        llama_batch b = llama_batch_get_one(toks.data(), n);
        if (llama_decode(ctx_, b) == 0) {
            sys_prefix_pos_ = n;
        }
    }

    llama_model * model_ = nullptr;
    const llama_vocab * vocab_ = nullptr;
    llama_context * ctx_ = nullptr;
    mtmd_context * mtmd_ = nullptr;
    llama_sampler * sampler_ = nullptr;
    llama_pos sys_prefix_pos_ = 0;
};

bool read_exact(int fd, void * dst, size_t n) {
    uint8_t * p = static_cast<uint8_t *>(dst);
    while (n > 0) {
        ssize_t r = ::read(fd, p, n);
        if (r <= 0) return false;
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

bool write_exact(int fd, const void * src, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(src);
    while (n > 0) {
        ssize_t w = ::write(fd, p, n);
        if (w <= 0) return false;
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string mmproj_path;
    std::string sock_path;
    std::string bench_rgb;
    std::string bench_instr = "Click Save";
    int bench_w = 0, bench_h = 0, bench_iters = 3;
    int n_gpu_layers = 99, n_ctx = 4096, n_threads = 6, image_min_tokens = 1024;
    int crop_zoom = 1024, cascade_tight = 512;
    bool verify_tile = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "-m" || a == "--model") model_path = next();
        else if (a == "--mmproj") mmproj_path = next();
        else if (a == "--socket") sock_path = next();
        else if (a == "--ngl") n_gpu_layers = std::stoi(next());
        else if (a == "--ctx") n_ctx = std::stoi(next());
        else if (a == "--threads") n_threads = std::stoi(next());
        else if (a == "--image-min-tokens") image_min_tokens = std::stoi(next());
        else if (a == "--crop-zoom") crop_zoom = std::stoi(next());
        else if (a == "--cascade-tight") cascade_tight = std::stoi(next());
        else if (a == "--verify-tile") verify_tile = true;
        else if (a == "--bench-rgb") bench_rgb = next();
        else if (a == "--bench-w") bench_w = std::stoi(next());
        else if (a == "--bench-h") bench_h = std::stoi(next());
        else if (a == "--bench-instr") bench_instr = next();
        else if (a == "--bench-iters") bench_iters = std::stoi(next());
        else if (a == "-h" || a == "--help") {
            std::cout << "obuntu-inferd -m MODEL.gguf --mmproj MMPROJ.gguf [--socket PATH | --bench-rgb FILE --bench-w W --bench-h H]\n";
            return 0;
        }
    }

    if (model_path.empty()) {
        std::cerr << "Error: -m MODEL.gguf is required\n";
        return 2;
    }

    ObuntuInferEngine eng;
    if (!eng.init(model_path, mmproj_path, n_gpu_layers, n_ctx, n_threads, image_min_tokens)) {
        return 1;
    }
    std::cerr << "[obuntu-inferd] ready (pinned_prefix_tokens=" << eng.pinned_prefix_tokens()
              << ", ngl=" << n_gpu_layers << ", image_min_tokens=" << image_min_tokens << ")\n";

    if (!bench_rgb.empty()) {
        std::ifstream f(bench_rgb, std::ios::binary);
        if (!f) { std::cerr << "Cannot open " << bench_rgb << "\n"; return 1; }
        RgbImage im{bench_w, bench_h, std::vector<uint8_t>(static_cast<size_t>(bench_w) * bench_h * 3)};
        f.read(reinterpret_cast<char *>(im.data.data()), static_cast<std::streamsize>(im.data.size()));
        for (int it = 0; it < bench_iters; ++it) {
            auto r = eng.ground_cascade(im, bench_instr, crop_zoom, cascade_tight, verify_tile);
            std::cout << "{\"iter\":" << (it + 1)
                      << ",\"valid\":" << (r.pt.valid ? "true" : "false")
                      << ",\"x\":" << r.pt.x << ",\"y\":" << r.pt.y
                      << ",\"stages\":" << r.stages
                      << ",\"ms\":" << r.ms
                      << ",\"raw\":\"" << json_escape(r.raw) << "\"}\n" << std::flush;
        }
        return 0;
    }

    if (sock_path.empty()) {
        const char * xdg = std::getenv("XDG_RUNTIME_DIR");
        sock_path = std::string(xdg ? xdg : "/tmp") + "/obuntu-inferd.sock";
    }
    ::unlink(sock_path.c_str());
    int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); return 1; }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        return 1;
    }
    if (::listen(srv, 16) != 0) { std::perror("listen"); return 1; }
    std::cerr << "[obuntu-inferd] listening on unix://" << sock_path << "\n";

    while (true) {
        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        uint32_t meta_len = 0;
        if (read_exact(cli, &meta_len, 4) && meta_len > 0 && meta_len < (1u << 20)) {
            std::string meta(meta_len, '\0');
            uint32_t rgb_len = 0;
            if (read_exact(cli, meta.data(), meta_len) && read_exact(cli, &rgb_len, 4)) {
                int w = extract_json_int(meta, "w", 0);
                int h = extract_json_int(meta, "h", 0);
                int cz = extract_json_int(meta, "crop_zoom", crop_zoom);
                int ct = extract_json_int(meta, "cascade_tight", cascade_tight);
                int vt = extract_json_int(meta, "verify_tile", verify_tile ? 1 : 0);
                std::string instr = extract_json_str(meta, "instruction").value_or("");
                std::string resp;
                if (w > 0 && h > 0 && rgb_len == static_cast<uint32_t>(w) * h * 3) {
                    RgbImage im{w, h, std::vector<uint8_t>(rgb_len)};
                    if (read_exact(cli, im.data.data(), rgb_len)) {
                        auto r = eng.ground_cascade(im, instr, cz, ct, vt != 0);
                        std::ostringstream os;
                        os << "{\"ok\":" << (r.pt.valid ? "true" : "false")
                           << ",\"x\":" << r.pt.x << ",\"y\":" << r.pt.y
                           << ",\"stages\":" << r.stages
                           << ",\"tile_rescued\":" << (r.tile_rescued ? "true" : "false")
                           << ",\"ms\":" << r.ms
                           << ",\"raw\":\"" << json_escape(r.raw) << "\"}";
                        resp = os.str();
                    }
                } else if (extract_json_str(meta, "op").value_or("") == "health") {
                    resp = "{\"status\":\"ok\",\"pinned_prefix_tokens\":" + std::to_string(eng.pinned_prefix_tokens()) + "}";
                } else {
                    resp = "{\"ok\":false,\"error\":\"invalid_frame\"}";
                }
                uint32_t rlen = static_cast<uint32_t>(resp.size());
                write_exact(cli, &rlen, 4);
                write_exact(cli, resp.data(), rlen);
            }
        }
        ::close(cli);
    }
    return 0;
}
