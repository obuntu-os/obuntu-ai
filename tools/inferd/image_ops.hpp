// Image maths for obuntu-inferd: RGB24 crop and a bicubic resize that is bit-identical to Pillow
// (Image.resize BICUBIC, fixed point with 22 fractional bits) and to libmtmd's own preprocessing.
//
// Why bit-identical: the vision actor was trained and benchmarked on Pillow-resized screens, so a
// different filter (the engine used nearest-neighbour before) silently changes what the model sees.
// Reference: Pillow src/libImaging/Resample.c. The AVX2 path computes the same int32 sums as the
// scalar path (integer addition is order independent), so the two cannot drift apart.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#define INFERD_X86 1
#endif

namespace inferd {

struct RgbImage {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> data;  // w * h * 3 RGB24
    bool operator==(const RgbImage & o) const { return w == o.w && h == o.h && data == o.data; }
};

struct Box {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int w() const { return std::max(1, x1 - x0); }
    int h() const { return std::max(1, y1 - y0); }
};

inline RgbImage crop_rgb(const RgbImage & src, Box b) {
    const int cw = b.w(), ch = b.h();
    RgbImage dst{cw, ch, std::vector<uint8_t>(static_cast<size_t>(cw) * ch * 3)};
    for (int y = 0; y < ch; ++y) {
        std::memcpy(dst.data.data() + static_cast<size_t>(y) * cw * 3,
                    src.data.data() + (static_cast<size_t>(b.y0 + y) * src.w + b.x0) * 3,
                    static_cast<size_t>(cw) * 3);
    }
    return dst;
}

namespace detail {

constexpr int kPrec = 32 - 8 - 2;

struct Coeffs {
    int ksize = 0;
    std::vector<int> first, count;
    std::vector<int32_t> k;  // out * ksize
};

inline double bicubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

inline Coeffs precompute(int in, int out) {
    const double scale = static_cast<double>(in) / out;
    const double fscale = std::max(scale, 1.0);
    const double support = 2.0 * fscale;
    const double ss = 1.0 / fscale;
    Coeffs c;
    c.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    c.first.resize(out);
    c.count.resize(out);
    c.k.assign(static_cast<size_t>(out) * c.ksize, 0);
    std::vector<double> w(c.ksize);
    for (int i = 0; i < out; ++i) {
        const double center = (i + 0.5) * scale;
        const int lo = std::max(0, static_cast<int>(center - support + 0.5));
        const int n = std::min(in, static_cast<int>(center + support + 0.5)) - lo;
        double sum = 0.0;
        for (int x = 0; x < n; ++x) {
            w[x] = bicubic((x + lo - center + 0.5) * ss);
            sum += w[x];
        }
        for (int x = 0; x < n; ++x) {
            const double v = (sum != 0.0 ? w[x] / sum : w[x]) * (1 << kPrec);
            c.k[static_cast<size_t>(i) * c.ksize + x] = static_cast<int32_t>(v < 0 ? v - 0.5 : v + 0.5);
        }
        c.first[i] = lo;
        c.count[i] = n;
    }
    return c;
}

inline uint8_t clip8(int32_t v) {
    v >>= kPrec;
    return static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v);
}

inline void horizontal_px(const uint8_t * row, uint8_t * out, const int32_t * k, int n) {
    int32_t s0 = 1 << (kPrec - 1), s1 = s0, s2 = s0;
    for (int x = 0; x < n; ++x, row += 3) {
        s0 += row[0] * k[x];
        s1 += row[1] * k[x];
        s2 += row[2] * k[x];
    }
    out[0] = clip8(s0);
    out[1] = clip8(s1);
    out[2] = clip8(s2);
}

inline void horizontal_scalar(const RgbImage & s, RgbImage & d, const Coeffs & c, int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
        const uint8_t * row = s.data.data() + static_cast<size_t>(y) * s.w * 3;
        uint8_t * out = d.data.data() + static_cast<size_t>(y) * d.w * 3;
        for (int i = 0; i < d.w; ++i) {
            horizontal_px(row + c.first[i] * 3, out + i * 3, &c.k[static_cast<size_t>(i) * c.ksize], c.count[i]);
        }
    }
}

inline void vertical_span(const uint8_t * src, size_t stride, uint8_t * out, const int32_t * k, int n, size_t from, size_t to) {
    for (size_t i = from; i < to; ++i) {
        int32_t s = 1 << (kPrec - 1);
        for (int y = 0; y < n; ++y) s += src[y * stride + i] * k[y];
        out[i] = clip8(s);
    }
}

inline void vertical_scalar(const RgbImage & s, RgbImage & d, const Coeffs & c) {
    const size_t stride = static_cast<size_t>(s.w) * 3;
    for (int i = 0; i < d.h; ++i) {
        vertical_span(s.data.data() + c.first[i] * stride, stride, d.data.data() + i * stride,
                      &c.k[static_cast<size_t>(i) * c.ksize], c.count[i], 0, stride);
    }
}

#ifdef INFERD_X86
// Two rows at once: one RGBx pixel of each row per 128-bit lane.
__attribute__((target("avx2"))) inline void horizontal_avx2(const RgbImage & s, RgbImage & d, const Coeffs & c) {
    const size_t sst = static_cast<size_t>(s.w) * 3, dst = static_cast<size_t>(d.w) * 3;
    const __m256i half = _mm256_set1_epi32(1 << (kPrec - 1));
    int y = 0;
    for (; y + 2 <= s.h; y += 2) {
        const uint8_t * r0 = s.data.data() + y * sst;
        const uint8_t * r1 = r0 + sst;
        uint8_t * o0 = d.data.data() + y * dst;
        uint8_t * o1 = o0 + dst;
        for (int i = 0; i < d.w; ++i) {
            const int32_t * k = &c.k[static_cast<size_t>(i) * c.ksize];
            const int lo = c.first[i], n = c.count[i];
            if (lo + n >= s.w) {  // a 4-byte load of the last pixel would read past the row
                horizontal_px(r0 + lo * 3, o0 + i * 3, k, n);
                horizontal_px(r1 + lo * 3, o1 + i * 3, k, n);
                continue;
            }
            const uint8_t * p0 = r0 + lo * 3;
            const uint8_t * p1 = r1 + lo * 3;
            __m256i acc = half;
            for (int x = 0; x < n; ++x, p0 += 3, p1 += 3) {
                int32_t a, b;
                std::memcpy(&a, p0, 4);
                std::memcpy(&b, p1, 4);
                const __m256i px = _mm256_cvtepu8_epi32(_mm_insert_epi32(_mm_cvtsi32_si128(a), b, 1));
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(px, _mm256_set1_epi32(k[x])));
            }
            acc = _mm256_srai_epi32(acc, kPrec);
            const __m128i w16 = _mm_packs_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            const __m128i b8 = _mm_packus_epi16(w16, w16);
            const uint32_t v0 = static_cast<uint32_t>(_mm_cvtsi128_si32(b8));
            const uint32_t v1 = static_cast<uint32_t>(_mm_extract_epi32(b8, 1));
            std::memcpy(o0 + i * 3, &v0, 3);
            std::memcpy(o1 + i * 3, &v1, 3);
        }
    }
    horizontal_scalar(s, d, c, y, s.h);
}

// 32 output bytes per step, one tap (= one source row) at a time.
__attribute__((target("avx2"))) inline void vertical_avx2(const RgbImage & s, RgbImage & d, const Coeffs & c) {
    const size_t stride = static_cast<size_t>(s.w) * 3;
    const __m256i half = _mm256_set1_epi32(1 << (kPrec - 1));
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int i = 0; i < d.h; ++i) {
        const int32_t * k = &c.k[static_cast<size_t>(i) * c.ksize];
        const uint8_t * src = s.data.data() + c.first[i] * stride;
        uint8_t * out = d.data.data() + i * stride;
        const int n = c.count[i];
        size_t x = 0;
        for (; x + 32 <= stride; x += 32) {
            __m256i a0 = half, a1 = half, a2 = half, a3 = half;
            const uint8_t * p = src + x;
            for (int y = 0; y < n; ++y, p += stride) {
                const __m256i w = _mm256_set1_epi32(k[y]);
                auto load = [&](int off) __attribute__((target("avx2"))) {
                    return _mm256_mullo_epi32(w, _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p + off))));
                };
                a0 = _mm256_add_epi32(a0, load(0));
                a1 = _mm256_add_epi32(a1, load(8));
                a2 = _mm256_add_epi32(a2, load(16));
                a3 = _mm256_add_epi32(a3, load(24));
            }
            const __m256i lo = _mm256_packs_epi32(_mm256_srai_epi32(a0, kPrec), _mm256_srai_epi32(a1, kPrec));
            const __m256i hi = _mm256_packs_epi32(_mm256_srai_epi32(a2, kPrec), _mm256_srai_epi32(a3, kPrec));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + x),
                                _mm256_permutevar8x32_epi32(_mm256_packus_epi16(lo, hi), order));
        }
        vertical_span(src, stride, out, k, n, x, stride);
    }
}
#endif

}  // namespace detail

// Pillow Image.resize((nw, nh), BICUBIC): horizontal pass, then vertical pass.
// (Pillow 13 swaps the passes when the result is wider and shorter; libmtmd never does, nor do we.)
inline RgbImage resize_bicubic(const RgbImage & src, int nw, int nh, bool allow_simd = true) {
#ifdef INFERD_X86
    const bool simd = allow_simd && __builtin_cpu_supports("avx2");
#else
    const bool simd = false;
    (void) allow_simd;
#endif
    const RgbImage * cur = &src;
    RgbImage tmp;
    if (nw != src.w) {
        const auto c = detail::precompute(src.w, nw);
        tmp = {nw, src.h, std::vector<uint8_t>(static_cast<size_t>(nw) * src.h * 3)};
#ifdef INFERD_X86
        if (simd) detail::horizontal_avx2(src, tmp, c); else
#endif
        detail::horizontal_scalar(src, tmp, c, 0, src.h);
        cur = &tmp;
    }
    if (nh == src.h) return *cur;
    const auto c = detail::precompute(src.h, nh);
    RgbImage out{nw, nh, std::vector<uint8_t>(static_cast<size_t>(nw) * nh * 3)};
#ifdef INFERD_X86
    if (simd) detail::vertical_avx2(*cur, out, c); else
#endif
    detail::vertical_scalar(*cur, out, c);
    return out;
}

// Size Pillow's Image.thumbnail((edge, edge)) picks: never enlarges, keeps the aspect ratio.
inline std::pair<int, int> thumbnail_size(int w, int h, int edge) {
    if (edge >= w && edge >= h) return {w, h};
    const double aspect = static_cast<double>(w) / h;
    auto pick = [](double v, auto err) {
        const double lo = std::floor(v), hi = std::ceil(v);
        return std::max(1, static_cast<int>(err(hi) < err(lo) ? hi : lo));
    };
    if (1.0 >= aspect) {
        return {pick(edge * aspect, [&](double n) { return std::fabs(aspect - n / edge); }), edge};
    }
    return {edge, pick(edge / aspect, [&](double n) { return n == 0 ? 0.0 : std::fabs(aspect - edge / n); })};
}

// Image.thumbnail((edge, edge)). Pillow box-reduces first above a 4x ratio (screens wider than 6144 px
// for edge 1536); this always runs the full bicubic filter, which is what Pillow approximates there.
inline RgbImage thumbnail(const RgbImage & src, int edge) {
    const auto [nw, nh] = thumbnail_size(src.w, src.h, edge);
    return nw == src.w && nh == src.h ? src : resize_bicubic(src, nw, nh);
}

}  // namespace inferd
