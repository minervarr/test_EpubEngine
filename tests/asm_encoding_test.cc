// asm_encoding_test -- hand-written assembly (asm/epub_x86.S) against the intrinsic kernels and the scalar reference of
// src/core/simd.cpp (included here so the anonymous-namespace kernels can be called directly): same bytes, same count, nothing
// written past the exact output size (guard bytes), every length 0..300, random text mixes and every single byte value.
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "simd.cpp"
#include "ceasm.h"

using namespace ce::simd;
static std::mt19937_64 rng(11);
static long g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { if (++g_fail < 25) { std::printf("FAIL %d %s ", __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)
constexpr int G = 64;
// cp1252: only the first `wn` bytes are the result (a 16-byte store may leave scratch inside the 3n capacity); the guard after 3n must be intact.
static bool cp_ok(const std::vector<char>& x, const std::vector<char>& want, std::size_t wn, std::size_t cap) {
    if (std::memcmp(x.data(), want.data(), wn) != 0) return false;
    for (std::size_t i = cap; i < x.size(); ++i) if (x[i] != 0x55) return false;
    return true;
}

static std::vector<std::uint8_t> mix(std::size_t n, unsigned hi_x1000, unsigned c1_x1000) {
    std::vector<std::uint8_t> v(n);
    for (auto& b : v) {
        const unsigned r = (unsigned)(rng() % 1000);
        b = r < c1_x1000 ? (std::uint8_t)(0x80 + rng() % 32) : r < c1_x1000 + hi_x1000 ? (std::uint8_t)(0xA0 + rng() % 96) : (std::uint8_t)(rng() % 128);
    }
    return v;
}

int main() {
    const bool a2 = isa_available(Isa::Avx2), a5 = isa_available(Isa::Avx512);
    struct Mx { unsigned hi, c1; };
    const Mx mixes[] = {{0, 0}, {30, 1}, {300, 5}, {250, 250}, {1000, 0}, {0, 1000}, {500, 500}};
    for (std::size_t n = 0; n <= 300; ++n) {
        for (const Mx m : mixes) {
            const auto in = mix(n, m.hi, m.c1);
            // Latin-1
            {
                const std::size_t exact = n + count_high_scalar(in.data(), n);
                std::vector<char> want(exact + G, 0x55);
                const std::size_t wn = latin1_scalar(in.data(), n, want.data());
                CHECK(wn == exact, "scalar latin1 len");
                if (a2) {
                    std::vector<char> x(exact + G, 0x55), y(exact + G, 0x55);
                    const std::size_t da = ceasm_latin1_avx2(in.data(), n, x.data(), exact), db = convert_avx2<false>(in.data(), n, y.data(), exact);
                    CHECK(da == db && x == y && x == want, "latin1 avx2 n=%zu mix=%u/%u da=%zu db=%zu", n, m.hi, m.c1, da, db);
                }
                if (a5) {
                    std::vector<char> x(exact + G, 0x55), y(exact + G, 0x55);
                    const std::size_t da = ceasm_latin1_avx512(in.data(), n, x.data(), exact), db = convert_avx512<false>(in.data(), n, y.data(), exact);
                    CHECK(da == db && x == y && x == want, "latin1 avx512 n=%zu mix=%u/%u da=%zu db=%zu", n, m.hi, m.c1, da, db);
                }
            }
            // Windows-1252 (output capacity 3n as the public API allows; guards sit after 3n)
            {
                std::vector<char> want(3 * n + G, 0x55);
                const std::size_t wn = cp1252_scalar(in.data(), n, want.data());
                if (a2) {
                    std::vector<char> x(3 * n + G, 0x55), y(3 * n + G, 0x55);
                    const std::size_t da = ceasm_cp1252_avx2(in.data(), n, x.data(), 3 * n), db = convert_avx2<true>(in.data(), n, y.data(), 3 * n);
                    CHECK(da == db && da == wn && cp_ok(x, want, wn, 3 * n), "cp1252 avx2 n=%zu mix=%u/%u da=%zu db=%zu wn=%zu", n, m.hi, m.c1, da, db, wn);
                }
                if (a5) {
                    std::vector<char> x(3 * n + G, 0x55), y(3 * n + G, 0x55);
                    const std::size_t da = ceasm_cp1252_avx512(in.data(), n, x.data(), 3 * n), db = cp1252_avx512(in.data(), n, y.data());
                    CHECK(da == db && da == wn && cp_ok(x, want, wn, 3 * n), "cp1252 avx512 n=%zu mix=%u/%u da=%zu db=%zu wn=%zu", n, m.hi, m.c1, da, db, wn);
                }
            }
        }
    }
    // every byte value in every position of a block, both encodings
    for (int v = 0; v < 256; ++v)
        for (int pos : {0, 1, 7, 8, 15, 16, 31, 33}) {
            std::vector<std::uint8_t> in(64, 'a');
            in[pos] = (std::uint8_t)v;
            std::vector<char> want(3 * 64 + G, 0x55);
            const std::size_t wn = cp1252_scalar(in.data(), 64, want.data());
            if (a2) { std::vector<char> x(3 * 64 + G, 0x55); CHECK(ceasm_cp1252_avx2(in.data(), 64, x.data(), 3 * 64) == wn && cp_ok(x, want, wn, 3 * 64), "cp1252 avx2 byte %d pos %d", v, pos); }
            if (a5) { std::vector<char> x(3 * 64 + G, 0x55); CHECK(ceasm_cp1252_avx512(in.data(), 64, x.data(), 3 * 64) == wn && cp_ok(x, want, wn, 3 * 64), "cp1252 avx512 byte %d pos %d", v, pos); }
            const std::size_t ex = 64 + count_high_scalar(in.data(), 64);
            std::vector<char> w1(ex + G, 0x55);
            latin1_scalar(in.data(), 64, w1.data());
            if (a2) { std::vector<char> x(ex + G, 0x55); CHECK(ceasm_latin1_avx2(in.data(), 64, x.data(), ex) == ex && x == w1, "latin1 avx2 byte %d pos %d", v, pos); }
            if (a5) { std::vector<char> x(ex + G, 0x55); CHECK(ceasm_latin1_avx512(in.data(), 64, x.data(), ex) == ex && x == w1, "latin1 avx512 byte %d pos %d", v, pos); }
        }
    if (g_fail) { std::printf("asm_encoding_test: %ld failures\n", g_fail); return 1; }
    std::printf("asm_encoding_test: ok (avx2=%d avx512=%d)\n", (int)a2, (int)a5);
    return 0;
}
