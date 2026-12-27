// obuntu-inferd: Obuntu's in-process inference engine for the vision actor (GGUF + mmproj).
//
// Embeds libllama + libmtmd and answers "where is X on this screen?" over a private Unix socket.
// What it does that a generic llama-server plus client cannot:
//   - takes the raw RGB24 screen: no PNG encode, base64, HTTP or PNG decode per cascade stage
//   - runs GroundCascade (screen -> 1024 px crop -> 512 px crop) in process
//   - keeps the screen's KV cache while crops are read (one KV stream each), so the next question
//     about an unchanged screen skips its vision encode and prefill
//   - asks the model only for the characters of "(x, y)" that are not forced by the format
// The pixels and the prompt are byte-identical to the llama-server path (image_ops.hpp and
// ground_logic.hpp are tested against Pillow and bench_industry.py), so answers are comparable.

#include "chat_api.hpp"
#include "ground_logic.hpp"

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"
#include "nlohmann/json.hpp"
#ifdef INFERD_HTTP
#include "cpp-httplib/httplib.h"
#endif

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <ctime>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

namespace {

using namespace inferd;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Deleter {
    void operator()(llama_batch_ext * b) const { llama_batch_ext_free(b); }
    void operator()(mtmd_bitmap * b) const { mtmd_bitmap_free(b); }
    void operator()(mtmd_input_chunks * c) const { mtmd_input_chunks_free(c); }
    void operator()(mtmd_batch * b) const { mtmd_batch_free(b); }
};
template <class T> using Owned = std::unique_ptr<T, Deleter>;

const char * const kPointPrompt =
    "You are a GUI agent. Locate the screen element for this instruction and answer only "
    "with its click point as (x, y) in relative coordinates from 0 to 1000.\nInstruction: ";

struct Options {
    std::string cache_type = "q8_0";  // KV cache: f16, q8_0 or q4_0
    std::string model, mmproj, socket, alias, bench_rgb, bench_instr = "Click Save";
    int bench_w = 0, bench_h = 0, bench_iters = 3;
    int ngl = 99, ctx = 5120, slots = 2, threads = 4, ubatch = 512;
    int guess = 0;  // repeated tokens to check per step in a chat; faster, but not bit-identical to one by one
    int port = 0;  // OpenAI-compatible HTTP on 127.0.0.1 (0: off)
    int image_min_tokens = 1024, image_max_tokens = 0, max_edge = 1536;
    int crop_zoom = 1024, cascade_tight = 512;
    double agree = 0.03;
    double confident = 1.1;  // skip the zoom stages when stage 1 is at least this sure (above 1: never)
    bool verify_tile = false, free_decode = false, screen_cache = true;
};

// One model call: where the time went, what it read, how sure it was.
struct Call {
    std::string text;
    int img_w = 0, img_h = 0, image_tokens = 0, text_tokens = 0, steps = 0;
    bool cached = false;         // the picture was still in KV
    bool encode_cached = false;  // it was not, but its encoding was still there
    double confidence = 0;  // PointGrammar::confidence; 0 with free decoding
    double prep_ms = 0, encode_ms = 0, image_ms = 0, text_ms = 0, decode_ms = 0;
    std::vector<float> digit_p;  // probability of each chosen digit among the legal characters
    int prompt_tokens = 0, reused_tokens = 0;
    bool stopped = false;  // ended by itself, not by the token limit
    std::vector<std::pair<std::string, float>> pieces;  // answer tokens and their log-probabilities (chat only)
};

class Engine {
public:
    explicit Engine(const Options & o) : o_(o) {}

    ~Engine() {
        forget_picture();
        if (mtmd_) mtmd_free(mtmd_);
        if (ctx_) llama_free(ctx_);
        if (model_) llama_model_free(model_);
        llama_backend_free();
    }

    bool init() {
        const char * dir = std::getenv("OBUNTU_BACKEND_DIR");
        ggml_backend_load_all_from_path(dir && *dir ? dir : OBUNTU_DEFAULT_BACKEND_DIR);
        llama_backend_init();

        auto mp = llama_model_default_params();
        mp.n_gpu_layers = o_.ngl;
        model_ = llama_model_load_from_file(o_.model.c_str(), mp);
        if (!model_) return fail("cannot load model " + o_.model);
        vocab_ = llama_model_get_vocab(model_);

        auto cp = llama_context_default_params();
        cp.n_ctx = static_cast<uint32_t>(o_.ctx);
        cp.n_batch = 2048;
        cp.n_ubatch = static_cast<uint32_t>(o_.ubatch);
        cp.n_seq_max = static_cast<uint32_t>(o_.slots);
        cp.kv_unified = false;  // one KV stream per slot: a cached screen adds no attention cost to a crop
        cp.n_threads = cp.n_threads_batch = o_.threads;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = o_.cache_type == "f16" ? GGML_TYPE_F16 : o_.cache_type == "q4_0" ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
        ctx_ = llama_init_from_model(model_, cp);
        if (!ctx_) return fail("cannot create context");
        slot_ctx_ = static_cast<int>(llama_n_ctx(ctx_)) / o_.slots;

        auto vp = mtmd_context_params_default();
        vp.use_gpu = o_.ngl > 0;
        vp.n_threads = o_.threads;
        vp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        vp.image_min_tokens = o_.image_min_tokens;
        if (o_.image_max_tokens > 0) vp.image_max_tokens = o_.image_max_tokens;
        vp.print_timings = false;
        mtmd_ = mtmd_init_from_file(o_.mmproj.c_str(), model_, vp);
        if (!mtmd_) return fail("cannot load vision projector " + o_.mmproj);

        slots_.resize(o_.slots);
        // Forced decoding relies on every character of an answer being its own token.
        const Tokens probe = tokenize("(123, 4567890)");
        const std::string chars = "(123, 4567890)";
        char_tok_.fill(LLAMA_TOKEN_NULL);
        if (probe.size() == chars.size()) {
            for (size_t i = 0; i < chars.size(); ++i) char_tok_[static_cast<unsigned char>(chars[i])] = probe[i];
        } else if (!o_.free_decode) {
            std::cerr << "[obuntu-inferd] tokenizer merges digits: forced decoding is off\n";
            o_.free_decode = true;
        }
        return true;
    }

    // One question about one image. `point` asks for "(x, y)"; otherwise free greedy text.
    std::optional<Call> ask(RgbImage img, const std::string & question, bool point, int max_tokens) {
        Call c;
        auto t = Clock::now();
        c.img_w = img.w;
        c.img_h = img.h;
        // Same bytes as the model's own chat template for [image, text] with no system message.
        const Tokens pre = tokenize("<|im_start|>user\n");
        const Tokens post = tokenize(question + "<|im_end|>\n<|im_start|>assistant\n");
        const bool forced = point && !o_.free_decode;

        Slot * slot = open_slot(std::move(img), pre, c, t);
        if (!slot) return std::nullopt;
        c.image_tokens = slot->image_tokens;
        slot->used = ++clock_;

        t = Clock::now();
        Tokens text = slot->tail;  // "<|vision_end|>" and friends
        text.insert(text.end(), post.begin(), post.end());
        PointGrammar g;
        if (forced) {
            g.push('(');
            text.push_back(tok('('));
        }
        if (slot->cells + static_cast<int>(text.size()) + max_tokens > slot_ctx_) {
            std::cerr << "[obuntu-inferd] question too long for the context\n";
            return std::nullopt;
        }
        const llama_seq_id seq = static_cast<llama_seq_id>(slot - slots_.data());
        if (!feed_text(*slot, seq, text, c, t)) return std::nullopt;

        t = Clock::now();
        const bool ok = forced ? decode_point(*slot, seq, g, c) : decode_free(*slot, seq, point, max_tokens, c);
        c.decode_ms = ms_since(t);
        if (!ok) return std::nullopt;
        return c;
    }

    // A whole chat (already in the model's template), with at most one image between `before` and `after`.
    // Greedy. Wording repeated from earlier answers is checked several tokens at a time instead of one by one.
    std::optional<Call> chat(const std::string & before, RgbImage img, const std::string & after, int max_tokens, bool logprobs, std::string & why) {
        Call c;
        auto t = Clock::now();
        c.img_w = img.w;
        c.img_h = img.h;
        const Tokens pre = tokenize(before);
        Tokens text;
        Slot * slot = nullptr;
        why = "prompt does not fit the context";
        if (static_cast<int>(pre.size()) >= slot_ctx_) return std::nullopt;
        if (img.w > 0) {
            slot = open_slot(std::move(img), pre, c, t);
            if (!slot) {
                if (!too_long_) why.clear();
                return std::nullopt;
            }
            text = slot->tail;
            const Tokens post = tokenize(after);
            text.insert(text.end(), post.begin(), post.end());
        } else {
            text = tokenize(before + after);
            slot = open_text_slot(text);
        }
        c.image_tokens = slot->image_tokens;
        slot->used = ++clock_;
        c.prompt_tokens = slot->cells + static_cast<int>(text.size());
        const int room = slot_ctx_ - c.prompt_tokens;
        if (room < 1) return std::nullopt;
        why.clear();
        t = Clock::now();
        const llama_seq_id seq = static_cast<llama_seq_id>(slot - slots_.data());
        if (!feed_text(*slot, seq, text, c, t)) return std::nullopt;
        t = Clock::now();
        if (!decode_chat(*slot, seq, max_tokens > 0 ? std::min(max_tokens, room) : room, logprobs, c)) return std::nullopt;
        c.decode_ms = ms_since(t);
        return c;
    }

    const Options & options() const { return o_; }
    const mtmd_context * vision() const { return mtmd_; }

private:
    struct Slot {
        bool ready = false;
        RgbImage img;
        Tokens pre;       // tokens the caller put before the image
        Tokens head;      // the same plus "<|vision_start|>": everything in KV before the image
        Tokens tail;      // tokens libmtmd puts between the image and the text
        Tokens text;      // tokens in KV after the image
        llama_pos text_pos = 0;
        int cells = 0;    // KV cells used up to and including the image
        int image_tokens = 0;
        uint64_t used = 0;
    };

    static bool fail(const std::string & why) {
        std::cerr << "[obuntu-inferd] " << why << "\n";
        return false;
    }

    llama_token tok(char c) const { return char_tok_[static_cast<unsigned char>(c)]; }

    Tokens tokenize(const std::string & s) const {
        Tokens t(s.size() + 8);
        const int n = llama_tokenize(vocab_, s.c_str(), static_cast<int32_t>(s.size()), t.data(), static_cast<int32_t>(t.size()), false, true);
        t.resize(static_cast<size_t>(std::max(0, n)));
        return t;
    }

    static size_t common(const Tokens & a, const Tokens & b) {
        return static_cast<size_t>(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
    }

    // The slot to overwrite: one that shares a long prompt start if there is one, else the oldest. Slots with a
    // long system prompt go last, so the crops of a cascade do not push it out.
    template <class Shared> Slot * pick_slot(Shared shared) {
        constexpr size_t kLong = 64;
        Slot * best = &slots_[0];
        auto key = [&](Slot & s) {
            const size_t n = s.ready ? shared(s) : 0;
            return std::make_tuple(n >= kLong ? 0 : 1, s.ready && std::max(s.head.size(), s.img.w ? 0 : s.text.size()) >= kLong ? 1 : 0, s.used);
        };
        for (auto & s : slots_) if (key(s) < key(*best)) best = &s;
        return best;
    }

    // The slot that holds `pre` and this image, loading them if none does.
    Slot * open_slot(RgbImage img, const Tokens & pre, Call & c, Clock::time_point t) {
        too_long_ = false;
        if (o_.screen_cache) {
            for (auto & s : slots_) {
                if (s.ready && s.img.w > 0 && s.pre == pre && s.img == img) {
                    c.cached = true;
                    c.reused_tokens = s.cells;
                    return &s;
                }
            }
        }
        Slot * s = pick_slot([&](Slot & x) { return common(x.head, pre); });
        if (load_image(*s, std::move(img), pre, c, t)) return s;
        s->ready = false;
        return nullptr;
    }

    Slot * open_text_slot(const Tokens & text) {
        Slot * s = pick_slot([&](Slot & x) { return x.img.w ? size_t{0} : common(x.text, text); });
        if (!s->ready || s->img.w) {
            llama_memory_seq_rm(llama_get_memory(ctx_), static_cast<llama_seq_id>(s - slots_.data()), -1, -1);
            const uint64_t used = s->used;
            *s = Slot{};
            s->used = used;
            s->ready = true;
        }
        return s;
    }

    // Put `text` after the image, keeping what the slot already holds of it.
    bool feed_text(Slot & s, llama_seq_id seq, const Tokens & text, Call & c, Clock::time_point t) {
        const size_t same = std::min(common(s.text, text), text.size() - 1);  // the last token must run: it gives the logits
        llama_memory_seq_rm(llama_get_memory(ctx_), seq, s.text_pos + static_cast<llama_pos>(same), -1);
        s.text.resize(same);
        if (!feed(s, seq, Tokens(text.begin() + static_cast<std::ptrdiff_t>(same), text.end()))) return false;
        llama_synchronize(ctx_);
        c.reused_tokens += static_cast<int>(same);
        c.text_tokens = static_cast<int>(text.size() - same);
        c.text_ms = ms_since(t);
        return true;
    }

    bool load_image(Slot & s, RgbImage img, const Tokens & pre, Call & c, Clock::time_point t) {
        const llama_seq_id seq = static_cast<llama_seq_id>(&s - slots_.data());
        const Tokens old_head = s.ready && s.img.w > 0 ? s.head : Tokens{};
        s.ready = false;
        s.text.clear();

        // The last picture's encoding is kept: a second question about it with other text in front (which the KV
        // cache cannot serve) skips the vision encode.
        const bool encoded = seen_.batch && seen_.img == img;
        if (!encoded) {
            forget_picture();
            Owned<mtmd_bitmap> bmp(mtmd_bitmap_init(static_cast<uint32_t>(img.w), static_cast<uint32_t>(img.h), img.data.data()));
            seen_.chunks.reset(mtmd_input_chunks_init());
            const char * marker = mtmd_default_marker();
            mtmd_input_text in{marker, std::strlen(marker), false, true};
            const mtmd_bitmap * bmps[1] = {bmp.get()};
            if (mtmd_tokenize(mtmd_, seen_.chunks.get(), &in, bmps, 1) != 0) return fail("image preprocessing failed");
        }
        const auto & chunks = seen_.chunks;

        Tokens head = pre;
        const mtmd_input_chunk * image = nullptr;
        s.tail.clear();
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks.get(), i);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t n = 0;
                const llama_token * p = mtmd_input_chunk_get_tokens_text(ch, &n);
                Tokens & dst = image ? s.tail : head;
                dst.insert(dst.end(), p, p + n);
            } else if (image) {
                return fail("models that split an image into several chunks are not supported");
            } else {
                image = ch;
            }
        }
        if (!image) return fail("no image chunk");
        s.image_tokens = static_cast<int>(mtmd_input_chunk_get_n_tokens(image));
        s.cells = static_cast<int>(head.size()) + s.image_tokens;
        if (s.cells >= slot_ctx_) {
            too_long_ = true;
            return fail("image does not fit the context");
        }
        c.prep_ms = ms_since(t);

        t = Clock::now();
        if (!encoded) {
            Owned<mtmd_batch> fresh(mtmd_batch_init(mtmd_));
            if (mtmd_batch_add_chunk(fresh.get(), image) != 0 || mtmd_batch_encode(fresh.get()) != 0) return fail("vision encode failed");
            seen_.batch = std::move(fresh);
            seen_.img = img;
        }
        const auto & batch = seen_.batch;
        c.encode_cached = encoded;
#ifndef INFERD_HAS_BATCH_CHUNK
        float * embd = mtmd_batch_get_output_embd(batch.get(), image);
#endif
        c.encode_ms = ms_since(t);

        t = Clock::now();
        // The same system prompt as last time stays in KV; only the screen changed.
        const size_t same = common(old_head, head);
        llama_memory_seq_rm(llama_get_memory(ctx_), seq, same ? static_cast<llama_pos>(same) : -1, -1);
        c.reused_tokens = static_cast<int>(same);
        s.text_pos = static_cast<llama_pos>(same);
        if (!feed(s, seq, Tokens(head.begin() + static_cast<std::ptrdiff_t>(same), head.end()))) return false;
        llama_pos past = static_cast<llama_pos>(head.size());
        const int n_batch = static_cast<int>(llama_n_batch(ctx_));
#ifdef INFERD_HAS_BATCH_CHUNK  // newer libmtmd: embeddings stay on the GPU
        const int rc = mtmd_helper_decode_batch_chunk(mtmd_, ctx_, image, batch.get(), past, seq, n_batch, &past, nullptr, nullptr);
#else
        const int rc = mtmd_helper_decode_image_chunk(mtmd_, ctx_, image, embd, past, seq, n_batch, &past, nullptr, nullptr);
#endif
        if (rc != 0) return fail("image prefill failed");
        llama_synchronize(ctx_);
        c.image_ms = ms_since(t);
        s.text.clear();
        s.text_pos = past;
        s.pre = pre;
        s.head = std::move(head);
        s.img = std::move(img);
        s.ready = true;
        return true;
    }

    // Decode tokens after what the slot already holds; logits for the last one, or for all of a short run.
    bool feed(Slot & s, llama_seq_id seq, const Tokens & toks, bool all_logits = false) {
        if (!batch_) batch_.reset(llama_batch_ext_init(ctx_));
        const size_t cap = llama_n_batch(ctx_);
        for (size_t at = 0; at < toks.size(); at += cap) {
            llama_batch_ext_clear(batch_.get());
            const size_t end = std::min(toks.size(), at + cap);
            for (size_t i = at; i < end; ++i) {
                const int32_t idx = llama_batch_ext_add_token(batch_.get(), seq, toks[i]);
                if (idx < 0) return fail("batch rejected a token");
                const llama_pos pos = s.text_pos + static_cast<llama_pos>(s.text.size());
                llama_batch_ext_set_pos(batch_.get(), idx, &pos);
                if (all_logits || i + 1 == toks.size()) llama_batch_ext_set_output_logits(batch_.get(), idx, true);
                s.text.push_back(toks[i]);
            }
            if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_.get()) != 0) {
                s.ready = false;
                return fail("decode failed");
            }
        }
        return true;
    }

    bool decode_point(Slot & s, llama_seq_id seq, PointGrammar & g, Call & c) {
        Tokens pending;
        for (std::string legal; !(legal = g.allowed()).empty();) {
            char pick = legal[0];
            double p = 1.0;
            if (legal.size() > 1) {
                if (!pending.empty()) {
                    if (!feed(s, seq, pending)) return false;
                    pending.clear();
                    ++c.steps;
                }
                const float * logits = llama_get_logits_ith(ctx_, -1);
                if (!logits) return false;
                float best = -INFINITY;
                for (char ch : legal) if (const float v = logits[tok(ch)]; v > best) { best = v; pick = ch; }
                double z = 0;
                for (char ch : legal) z += std::exp(static_cast<double>(logits[tok(ch)] - best));
                p = 1.0 / z;
                c.digit_p.push_back(static_cast<float>(p));
            }
            g.push(pick, p);
            pending.push_back(tok(pick));
        }
        c.text = g.text();
        c.confidence = g.confidence();
        return true;
    }

    bool decode_free(Slot & s, llama_seq_id seq, bool point, int max_tokens, Call & c) {
        const int n_vocab = llama_vocab_n_tokens(vocab_);
        for (int i = 0; i < max_tokens; ++i) {
            const float * logits = llama_get_logits_ith(ctx_, -1);
            if (!logits) return false;
            const llama_token best = static_cast<llama_token>(std::max_element(logits, logits + n_vocab) - logits);
            if (llama_vocab_is_eog(vocab_, best)) break;
            char piece[256];
            const int n = llama_token_to_piece(vocab_, best, piece, sizeof(piece), 0, false);
            if (n > 0) c.text.append(piece, static_cast<size_t>(n));
            if (point && c.text.find('(') != std::string::npos && c.text.find(')') != std::string::npos) break;
            if (!feed(s, seq, {best})) return false;
            ++c.steps;
        }
        return true;
    }

    bool decode_chat(Slot & s, llama_seq_id seq, int max_tokens, bool logprobs, Call & c) {
        const int n_vocab = llama_vocab_n_tokens(vocab_);
        Tokens out, run;  // the answer so far; tokens decoded in the last step
        for (int ready = 1;;) {
            // Logits are there for the last `ready` positions: one the answer reached, then guesses to check.
            size_t kept = 0;
            for (int at = 0; at < ready; ++at) {
                const float * logits = llama_get_logits_ith(ctx_, at - ready);
                if (!logits) return false;
                const float * top = std::max_element(logits, logits + n_vocab);
                const llama_token best = static_cast<llama_token>(top - logits);
                if (llama_vocab_is_eog(vocab_, best)) {
                    c.stopped = true;
                    break;
                }
                double z = 1;
                if (logprobs) {
                    z = 0;
                    for (int v = 0; v < n_vocab; ++v) z += std::exp(logits[v] - *top);
                }
                char piece[256];
                const int n = llama_token_to_piece(vocab_, best, piece, sizeof(piece), 0, false);
                c.pieces.emplace_back(std::string(piece, static_cast<size_t>(std::max(0, n))), static_cast<float>(-std::log(z)));
                c.text += c.pieces.back().first;
                out.push_back(best);
                if (static_cast<int>(out.size()) >= max_tokens) break;
                if (at + 1 < ready && run[static_cast<size_t>(at) + 1] != best) break;
                ++kept;
            }
            const bool done = c.stopped || static_cast<int>(out.size()) >= max_tokens;
            if (done) break;
            // Drop guesses the model did not confirm. All of `run` up to the last confirmed token stays.
            if (!run.empty()) {
                const size_t good = std::min(run.size(), kept == static_cast<size_t>(ready) ? run.size() : kept + 1);
                const size_t len = s.text.size() - (run.size() - good);
                llama_memory_seq_rm(llama_get_memory(ctx_), seq, s.text_pos + static_cast<llama_pos>(len), -1);
                s.text.resize(len);
            }
            run = {out.back()};
            const size_t room = static_cast<size_t>(max_tokens) - out.size();
            const Tokens guess = guess_next(past_, out, std::min<size_t>(static_cast<size_t>(std::max(0, o_.guess)), room));
            run.insert(run.end(), guess.begin(), guess.end());
            if (!feed(s, seq, run, true)) return false;
            ready = static_cast<int>(run.size());
            ++c.steps;
        }
        past_.push_front(std::move(out));
        if (past_.size() > 8) past_.pop_back();
        return true;
    }

    Options o_;
    std::deque<Tokens> past_;  // latest answers, newest first
    bool too_long_ = false;
    llama_model * model_ = nullptr;
    const llama_vocab * vocab_ = nullptr;
    llama_context * ctx_ = nullptr;
    mtmd_context * mtmd_ = nullptr;
    Owned<llama_batch_ext> batch_;
    std::vector<Slot> slots_;
    std::array<llama_token, 256> char_tok_{};
    int slot_ctx_ = 0;
    struct Seen {
        RgbImage img;
        Owned<mtmd_input_chunks> chunks;
        Owned<mtmd_batch> batch;
    } seen_;
    void forget_picture() {  // the batch points into the chunks: it goes first
        seen_.batch.reset();
        seen_.chunks.reset();
        seen_.img = {};
    }
    uint64_t clock_ = 0;
};

RgbImage draw_crosshair_crop(const RgbImage & src, Point pt, int size = 448) {
    const Box b = crop_box_around(pt, src.w, src.h, size, size);
    RgbImage im = crop_rgb(src, b);
    const int lx = py_round(pt.x - b.x0), ly = py_round(pt.y - b.y0);
    auto px = [&](int x, int y, const uint8_t * c) {
        if (x >= 0 && y >= 0 && x < im.w && y < im.h) std::memcpy(&im.data[(static_cast<size_t>(y) * im.w + x) * 3], c, 3);
    };
    auto draw = [&](int thick, const uint8_t * col) {
        const int rad = 14;
        for (int dy = -rad - thick; dy <= rad + thick; ++dy)
            for (int dx = -rad - thick; dx <= rad + thick; ++dx)
                if (std::abs(std::hypot(dx, dy) - rad) <= thick * 0.6) px(lx + dx, ly + dy, col);
        for (int t = -thick / 2; t <= thick / 2; ++t)
            for (int d = 6; d <= 24; ++d) {
                px(lx - d, ly + t, col);
                px(lx + d, ly + t, col);
                px(lx + t, ly - d, col);
                px(lx + t, ly + d, col);
            }
    };
    const uint8_t white[3] = {255, 255, 255}, red[3] = {255, 40, 40};
    draw(3, white);
    draw(1, red);
    return im;
}

struct Request {
    std::string instruction;
    int crop_zoom, cascade_tight;
    double agree, confident;
    bool verify_tile;
    std::optional<Point> start;  // "refine": stage 1 was answered elsewhere, start from its point
};

json call_json(const Call & c, const char * stage) {
    auto r = [](double v) { return std::round(v * 100) / 100; };
    return {{"stage", stage}, {"img", {c.img_w, c.img_h}}, {"image_tokens", c.image_tokens}, {"text_tokens", c.text_tokens},
            {"cached", c.cached}, {"encode_cached", c.encode_cached}, {"steps", c.steps}, {"prep_ms", r(c.prep_ms)}, {"encode_ms", r(c.encode_ms)},
            {"image_ms", r(c.image_ms)}, {"text_ms", r(c.text_ms)}, {"decode_ms", r(c.decode_ms)}, {"confidence", c.confidence}, {"digit_p", c.digit_p}, {"text", c.text}};
}

json ground(Engine & eng, const RgbImage & full, const Request & rq) {
    const auto t0 = Clock::now();
    const int w = full.w, h = full.h;
    json calls = json::array();
    const std::string prompt = kPointPrompt + rq.instruction;
    std::string raw;
    double resize_ms = 0;
    double sure = 0;
    bool failed = false;  // the engine broke: never report that as "not on this screen"

    // Ask about `im` (a view of the screen at `view`); returns the answer in screen pixels.
    auto locate = [&](RgbImage im, Box view, const std::string & question, const char * stage) -> Point {
        const auto t = Clock::now();
        im = thumbnail(im, eng.options().max_edge);
        resize_ms += ms_since(t);
        const auto c = eng.ask(std::move(im), question, true, 48);
        if (!c) {
            failed = true;
            return {};
        }
        calls.push_back(call_json(*c, stage));
        const Point p = parse_point_1000(c->text, view.w(), view.h());
        if (!p.valid) return {};
        raw = c->text;
        sure = c->confidence;
        return {view.x0 + p.x, view.y0 + p.y, true};
    };
    auto confirm = [&](Point p) {
        const std::string q = "Look at the red crosshair in this zoomed desktop screenshot. "
                              "Is the center of the red crosshair pointing directly at the UI element for: " + rq.instruction +
                              "\nAnswer ONLY YES or NO.";
        const auto c = eng.ask(draw_crosshair_crop(full, p), q, false, 8);
        failed |= !c;
        if (c) calls.push_back(call_json(*c, "verify"));
        return c ? parse_yes_no(c->text) : -1;
    };

    int stages = 0;
    bool rescued = false;
    Point pt;
    if (rq.start) {
        pt = *rq.start;
    } else {
        pt = locate(full, {0, 0, w, h}, prompt, "screen");
        ++stages;
    }
    if (pt.valid && sure < rq.confident && rq.crop_zoom > 0 && std::max(w, h) >= static_cast<int>(rq.crop_zoom * 1.4)) {
        const Point p1 = pt;
        const Box b2 = crop_box_around(p1, w, h, rq.crop_zoom, static_cast<int>(rq.crop_zoom * 0.65));
        const Point p2 = locate(crop_rgb(full, b2), b2, prompt, "crop");
        ++stages;
        if (p2.valid) {
            pt = p2;
            if (rq.cascade_tight > 0 && needs_tight_refinement(p1, p2, b2, w, h, rq.agree)) {
                const Box b3 = crop_box_around(p2, w, h, rq.cascade_tight, static_cast<int>(rq.cascade_tight * 0.65));
                const Point p3 = locate(crop_rgb(full, b3), b3, prompt, "tight");
                ++stages;
                if (p3.valid) pt = p3;
            }
        }
    }

    if (rq.verify_tile && pt.valid && std::max(w, h) >= 1600 && confirm(pt) == 0) {
        const std::string q = "You are a GUI agent inspecting one zoomed quadrant of a desktop screen. "
                              "If the UI element for the instruction below is clearly visible in this quadrant, "
                              "answer ONLY with its click point as (x, y) from 0 to 1000. "
                              "If the element is NOT in this quadrant, answer ONLY: NONE\nInstruction: " + rq.instruction;
        for (const Box & qb : quadrant_tiles(w, h)) {
            const auto c = eng.ask(thumbnail(crop_rgb(full, qb), eng.options().max_edge), q, false, 48);
            failed |= !c;
            if (!c) continue;
            calls.push_back(call_json(*c, "tile"));
            const Point qp = parse_point_1000(c->text, qb.w(), qb.h());
            if (!qp.valid) continue;  // "NONE"
            const Point cand{qb.x0 + qp.x, qb.y0 + qp.y, true};
            if (confirm(cand) != 1) continue;
            const Box rb = crop_box_around(cand, w, h, 512, 332);
            const Point rp = locate(crop_rgb(full, rb), rb, prompt, "tight");
            pt = rp.valid ? rp : cand;
            rescued = true;
            ++stages;
            break;
        }
    }
    if (failed) return {{"ok", false}, {"error", "engine_failed"}};
    return {{"ok", pt.valid}, {"x", pt.x}, {"y", pt.y}, {"stages", stages}, {"tile_rescued", rescued},
            {"ms", ms_since(t0)}, {"resize_ms", resize_ms}, {"raw", raw}, {"calls", calls}};
}

std::mutex g_engine;  // one GPU, one question at a time

#ifdef INFERD_HTTP
// The part of llama-server's API that Obuntu uses, on loopback only: /health, /v1/models, /v1/chat/completions.
void add_routes(httplib::Server & http, Engine & eng) {
    const std::string name = eng.options().alias.empty() ? eng.options().model : eng.options().alias;
    const auto send = [](httplib::Response & res, int status, const json & body) {
        res.status = status;
        res.set_content(body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    };
    const auto refuse = [send](httplib::Response & res, int status, const std::string & why) {
        send(res, status, {{"error", {{"code", status}, {"message", why}, {"type", status == 400 ? "invalid_request_error" : "server_error"}}}});
    };
    // Web pages may not use the engine: browsers send Origin on cross-site posts, Obuntu's own clients never do.
    http.set_pre_routing_handler([refuse](const httplib::Request & req, httplib::Response & res) {
        if (!req.has_header("Origin")) return httplib::Server::HandlerResponse::Unhandled;
        refuse(res, 403, "not available to web pages");
        return httplib::Server::HandlerResponse::Handled;
    });
    http.Get("/health", [send](const httplib::Request &, httplib::Response & res) { send(res, 200, {{"status", "ok"}, {"engine", "obuntu-inferd"}}); });
    http.Get("/v1/models", [send, name](const httplib::Request &, httplib::Response & res) {
        send(res, 200, {{"object", "list"}, {"data", {{{"id", name}, {"object", "model"}, {"owned_by", "obuntu-inferd"}}}}});
    });
    http.Post("/v1/chat/completions", [&eng, send, refuse, name](const httplib::Request & req, httplib::Response & res) {
        const auto t0 = Clock::now();
        ChatRequest rq;
        RgbImage img;
        try {
            rq = parse_chat(json::parse(req.body));
        } catch (const std::exception & e) {  // unsupported, malformed or wrongly typed
            return refuse(res, 400, e.what());
        }
        if (rq.image) {
            const auto file = mtmd_helper_bitmap_init_from_buf(eng.vision(), reinterpret_cast<const unsigned char *>(rq.image->data()),
                                                               rq.image->size(), false, mtmd_helper_init_opt_default());
            const Owned<mtmd_bitmap> bmp(file.bitmap);
            const int64_t w = bmp ? mtmd_bitmap_get_nx(bmp.get()) : 0, h = bmp ? mtmd_bitmap_get_ny(bmp.get()) : 0;
            if (w < 1 || h < 1 || static_cast<int64_t>(mtmd_bitmap_get_n_bytes(bmp.get())) != w * h * 3) return refuse(res, 400, "cannot read the image");
            const unsigned char * px = mtmd_bitmap_get_data(bmp.get());
            img = {static_cast<int>(w), static_cast<int>(h), std::vector<uint8_t>(px, px + w * h * 3)};
        }
        const double read_ms = ms_since(t0);
        std::string why;
        std::optional<Call> c;
        {
            const std::lock_guard<std::mutex> lock(g_engine);
            c = eng.chat(rq.before, std::move(img), rq.after, rq.max_tokens, rq.logprobs, why);
        }
        if (!c) return refuse(res, why.empty() ? 500 : 400, why.empty() ? "engine failed" : why);

        const int answered = static_cast<int>(c->pieces.size());
        const char * finish = c->stopped ? "stop" : "length";
        json logprobs;
        if (rq.logprobs) {
            json content = json::array();
            for (const auto & [piece, lp] : c->pieces) content.push_back({{"token", piece}, {"logprob", lp}, {"top_logprobs", json::array()}});
            logprobs = {{"content", content}};
        }
        json timings = call_json(*c, "chat");
        for (const char * key : {"text", "digit_p", "confidence", "stage"}) timings.erase(key);
        timings["reused_tokens"] = c->reused_tokens;
        timings["read_ms"] = read_ms;
        timings["total_ms"] = ms_since(t0);
        json body = {{"id", "chatcmpl-inferd"}, {"created", std::time(nullptr)}, {"model", name},
                     {"usage", {{"prompt_tokens", c->prompt_tokens}, {"completion_tokens", answered}, {"total_tokens", c->prompt_tokens + answered}}},
                     {"timings", timings}};
        const json message = {{"role", "assistant"}, {"content", c->text}};
        body["object"] = rq.stream ? "chat.completion.chunk" : "chat.completion";
        body["choices"] = {{{"index", 0}, {rq.stream ? "delta" : "message", message}, {"logprobs", logprobs}, {"finish_reason", finish}}};
        if (!rq.stream) return send(res, 200, body);
        // Clients that insist on streaming get the whole answer as one event.
        res.set_content("data: " + body.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\ndata: [DONE]\n\n", "text/event-stream");
    });
}
#endif

bool read_exact(int fd, void * dst, size_t n) {
    auto * p = static_cast<uint8_t *>(dst);
    while (n > 0) {
        const ssize_t r = ::read(fd, p, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

bool write_exact(int fd, const void * src, size_t n) {
    const auto * p = static_cast<const uint8_t *>(src);
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

// Frame: u32 json length, json, u32 pixel length, RGB24 pixels -> u32 json length, json.
json handle(Engine & eng, int fd) {
    const auto error = [](const char * why) { return json{{"ok", false}, {"error", why}}; };
    constexpr uint32_t kMaxPixels = 16384u * 8192u;
    uint32_t meta_len = 0, rgb_len = 0;
    if (!read_exact(fd, &meta_len, 4) || meta_len == 0 || meta_len > (1u << 20)) return error("bad_header");
    std::string text(meta_len, '\0');
    if (!read_exact(fd, text.data(), meta_len) || !read_exact(fd, &rgb_len, 4)) return error("bad_header");
    const json m = json::parse(text, nullptr, false);
    if (!m.is_object()) return error("bad_json");
    const auto t = Clock::now();
    try {
        const std::string op = m.value("op", "ground");
        if (op == "health") return {{"ok", true}, {"status", "ok"}, {"model", eng.options().model}, {"protocol", 2}};
        const int64_t w = m.value("w", int64_t{0}), h = m.value("h", int64_t{0});
        if ((op != "ground" && op != "refine") || w < 16 || h < 16 || w > 16384 || h > 16384 || w * h > kMaxPixels ||
            static_cast<int64_t>(rgb_len) != w * h * 3) {
            return error("invalid_frame");
        }
        RgbImage im{static_cast<int>(w), static_cast<int>(h), std::vector<uint8_t>(rgb_len)};
        if (!read_exact(fd, im.data.data(), rgb_len)) return error("short_frame");
        const double recv_ms = ms_since(t);
        const Options & o = eng.options();
        Request rq{m.value("instruction", ""), m.value("crop_zoom", o.crop_zoom), m.value("cascade_tight", o.cascade_tight),
                   m.value("agree", o.agree), m.value("confident", o.confident), m.value("verify_tile", o.verify_tile ? 1 : 0) != 0, std::nullopt};
        if (op == "refine") {
            const double x = m.at("x").get<double>(), y = m.at("y").get<double>();
            if (!(x >= 0 && y >= 0 && x < w && y < h)) return error("point_off_screen");
            rq.start = Point{x, y, true};
        }
        const std::lock_guard<std::mutex> lock(g_engine);
        json r = ground(eng, im, rq);
        r["recv_ms"] = recv_ms;
        return r;
    } catch (const std::exception &) {  // wrong JSON types: the client's mistake, not ours
        return error("bad_request");
    }
}

// Resolved before the model loads, so a bad path fails at once.
bool socket_address(std::string path, sockaddr_un & addr) {
    if (path.empty()) {
        const char * xdg = std::getenv("XDG_RUNTIME_DIR");
        if (!xdg || !*xdg) {
            std::cerr << "[obuntu-inferd] XDG_RUNTIME_DIR is not set: pass --socket\n";
            return false;
        }
        path = std::string(xdg) + "/obuntu-inferd.sock";
    }
    addr = {};
    addr.sun_family = AF_UNIX;
    if (path.size() >= sizeof(addr.sun_path)) {
        std::cerr << "[obuntu-inferd] socket path too long\n";
        return false;
    }
    std::memcpy(addr.sun_path, path.c_str(), path.size());
    return true;
}

int serve(Engine & eng, const sockaddr_un & addr) {
    ::unlink(addr.sun_path);
    const int srv = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    const mode_t old = ::umask(0177);  // screens are private: this user only
    const bool up = srv >= 0 && ::bind(srv, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) == 0 && ::listen(srv, 16) == 0;
    ::umask(old);
    if (!up) {
        std::perror("[obuntu-inferd] socket");
        return 1;
    }
    std::signal(SIGPIPE, SIG_IGN);  // a client that hangs up must not stop the engine
    std::cerr << "[obuntu-inferd] listening on " << addr.sun_path << "\n";
    while (true) {
        const int fd = ::accept4(srv, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd < 0) continue;
        const timeval limit{5, 0};  // a stalled client must not block the next one
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof(limit));
        const std::string out = handle(eng, fd).dump(-1, ' ', false, json::error_handler_t::replace);
        const uint32_t n = static_cast<uint32_t>(out.size());
        if (write_exact(fd, &n, 4)) write_exact(fd, out.data(), n);
        ::close(fd);
    }
}

int usage(int rc) {
    (rc ? std::cerr : std::cout) <<
        "obuntu-inferd -m MODEL.gguf --mmproj MMPROJ.gguf [--socket PATH | --bench-rgb FILE --bench-w W --bench-h H]\n"
        "  --port N (OpenAI-compatible chat on 127.0.0.1) --alias NAME --guess N --cache-type f16|q8_0|q4_0\n"
        "  --ngl N --ctx N --slots N --threads N --ubatch N --image-min-tokens N --image-max-tokens N --max-edge N\n"
        "  --crop-zoom N --cascade-tight N --agree F --confident F --verify-tile --free-decode --no-screen-cache\n"
        "  --bench-instr TEXT --bench-iters N\n";
    return rc;
}

}  // namespace

int main(int argc, char ** argv) {
    Options o;
    const std::vector<std::pair<std::string, std::string *>> strs = {
        {"-m", &o.model}, {"--model", &o.model}, {"--mmproj", &o.mmproj}, {"--socket", &o.socket}, {"--alias", &o.alias}, {"--cache-type", &o.cache_type},
        {"--bench-rgb", &o.bench_rgb}, {"--bench-instr", &o.bench_instr}};
    const std::vector<std::pair<std::string, int *>> ints = {
        {"--ngl", &o.ngl}, {"--ctx", &o.ctx}, {"--slots", &o.slots}, {"--threads", &o.threads}, {"--ubatch", &o.ubatch}, {"--port", &o.port}, {"--guess", &o.guess},
        {"--image-min-tokens", &o.image_min_tokens}, {"--image-max-tokens", &o.image_max_tokens}, {"--max-edge", &o.max_edge},
        {"--crop-zoom", &o.crop_zoom}, {"--cascade-tight", &o.cascade_tight}, {"--bench-w", &o.bench_w},
        {"--bench-h", &o.bench_h}, {"--bench-iters", &o.bench_iters}};
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto named = [&](auto & table) {
                return std::find_if(table.begin(), table.end(), [&](auto & e) { return e.first == a; });
            };
            if (a == "-h" || a == "--help") return usage(0);
            if (a == "--verify-tile") o.verify_tile = true;
            else if (a == "--free-decode") o.free_decode = true;
            else if (a == "--no-screen-cache") o.screen_cache = false;
            else if (i + 1 >= argc) return usage(2);
            else if (auto s = named(strs); s != strs.end()) *s->second = argv[++i];
            else if (auto n = named(ints); n != ints.end()) *n->second = std::stoi(argv[++i]);
            else if (a == "--agree") o.agree = std::stod(argv[++i]);
            else if (a == "--confident") o.confident = std::stod(argv[++i]);
            else return usage(2);
        }
    } catch (const std::exception &) {
        return usage(2);
    }
    if (o.model.empty() || o.mmproj.empty() || o.slots < 1 || (o.cache_type != "f16" && o.cache_type != "q8_0" && o.cache_type != "q4_0")) return usage(2);

    sockaddr_un addr{};
    if (o.bench_rgb.empty() && !socket_address(o.socket, addr)) return 1;
#ifdef INFERD_HTTP
    httplib::Server http;
    // Take over a port the previous engine has just left (its old connections stay in TIME_WAIT for a minute), but
    // never share one that is in use: the library's default, SO_REUSEPORT, gets both of these wrong.
    http.set_socket_options([](socket_t sock) {
        const int on = 1;
        ::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    });
    if (o.port && !http.bind_to_port("127.0.0.1", o.port)) {
        std::cerr << "[obuntu-inferd] cannot listen on port " << o.port << "\n";
        return 1;
    }
#else
    if (o.port) {
        std::cerr << "[obuntu-inferd] built without HTTP support\n";
        return 1;
    }
#endif
    Engine eng(o);
    if (!eng.init()) return 1;
    std::cerr << "[obuntu-inferd] ready (ngl=" << o.ngl << ", slots=" << o.slots << ", ctx=" << o.ctx
              << ", forced_decode=" << !eng.options().free_decode << ")\n";
#ifdef INFERD_HTTP
    std::thread web;
    if (o.port) {
        http.set_payload_max_length(64u << 20);
        add_routes(http, eng);
        web = std::thread([&] {
            http.listen_after_bind();
            std::cerr << "[obuntu-inferd] HTTP stopped\n";
            std::_Exit(1);  // let the service manager or launcher restart or fall back
        });
    }
#endif
    if (o.bench_rgb.empty()) return serve(eng, addr);

    RgbImage im{o.bench_w, o.bench_h, std::vector<uint8_t>(static_cast<size_t>(o.bench_w) * o.bench_h * 3)};
    std::ifstream f(o.bench_rgb, std::ios::binary);
    if (im.data.empty() || !f.read(reinterpret_cast<char *>(im.data.data()), static_cast<std::streamsize>(im.data.size()))) {
        std::cerr << "cannot read " << o.bench_rgb << "\n";
        return 1;
    }
    for (int i = 0; i < o.bench_iters; ++i) {
        std::cout << ground(eng, im, {o.bench_instr, o.crop_zoom, o.cascade_tight, o.agree, o.confident, o.verify_tile, std::nullopt}).dump(
                         -1, ' ', false, json::error_handler_t::replace) << std::endl;
    }
    return 0;
}
