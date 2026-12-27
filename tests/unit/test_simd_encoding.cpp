// Every accelerated Latin-1 / Windows-1252 path (AVX-512, AVX2, NEON) must produce exactly the bytes of an independent
// reference, for every length (so every tail), every byte value and runs of ASCII/non-ASCII mixes, without writing past
// the exact-size output buffer.
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "ce/simd.hpp"

namespace {

constexpr std::uint32_t kHigh1252[32] = {
    0x20ac, 0xfffd, 0x201a, 0x0192, 0x201e, 0x2026, 0x2020, 0x2021, 0x02c6, 0x2030, 0x0160, 0x2039, 0x0152, 0xfffd, 0x017d, 0xfffd,
    0xfffd, 0x2018, 0x2019, 0x201c, 0x201d, 0x2022, 0x2013, 0x2014, 0x02dc, 0x2122, 0x0161, 0x203a, 0x0153, 0xfffd, 0x017e, 0x0178,
};

void put(std::string &o, std::uint32_t cp) {
    if (cp <= 0x7f) o.push_back(static_cast<char>(cp));
    else if (cp <= 0x7ff) { o.push_back(static_cast<char>(0xc0 | (cp >> 6))); o.push_back(static_cast<char>(0x80 | (cp & 0x3f))); }
    else { o.push_back(static_cast<char>(0xe0 | (cp >> 12))); o.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f))); o.push_back(static_cast<char>(0x80 | (cp & 0x3f))); }
}
std::string ref_latin1(const std::vector<std::uint8_t> &in) { std::string o; for (auto b : in) put(o, b); return o; }
std::string ref_cp1252(const std::vector<std::uint8_t> &in) {
    std::string o;
    for (auto b : in) put(o, (b >= 0x80 && b <= 0x9f) ? kHigh1252[b - 0x80] : b);
    return o;
}

std::vector<std::uint8_t> sample(std::mt19937_64 &g, std::size_t n, int style) {
    std::vector<std::uint8_t> v(n);
    for (auto &b : v) {
        switch (style) {
        case 0: b = static_cast<std::uint8_t>(g()); break;                       // anything
        case 1: b = (g() % 20 == 0) ? static_cast<std::uint8_t>(0x80 | (g() & 0x7f)) : static_cast<std::uint8_t>(g() & 0x7f); break; // mostly ASCII
        case 2: b = static_cast<std::uint8_t>(0xa0 + g() % 96); break;           // no 0x80..0x9f: the cp1252 fast path
        default: b = static_cast<std::uint8_t>(0x80 + g() % 32); break;          // all in the cp1252 table
        }
    }
    return v;
}

} // namespace

TEST_CASE("SIMD Latin-1 and Windows-1252 to UTF-8 equal the reference on every ISA") {
    std::mt19937_64 g(99);
    int isas = 0;
    for (const auto isa : {ce::simd::Isa::Scalar, ce::simd::Isa::Avx2, ce::simd::Isa::Avx512, ce::simd::Isa::Neon}) {
        if (!ce::simd::isa_force(isa)) continue;
        ++isas;
        INFO("isa " << ce::simd::isa_name(isa));
        for (int style = 0; style < 4; ++style) {
            for (std::size_t n = 0; n <= 150; ++n) {
                const auto in = sample(g, n, style);
                const std::string want1 = ref_latin1(in), want2 = ref_cp1252(in);

                REQUIRE(ce::simd::latin1_utf8_length(in.data(), n) == want1.size());
                std::string a(want1.size() + 64, '\xAB'); // guard bytes after the exact size must stay untouched
                const std::size_t w1 = ce::simd::latin1_to_utf8(in.data(), n, a.data());
                REQUIRE(w1 == want1.size());
                REQUIRE(a.substr(0, w1) == want1);
                REQUIRE(a.find_first_not_of('\xAB', w1) == std::string::npos);

                std::string b(3 * n + 64, '\xAB');
                const std::size_t w2 = ce::simd::cp1252_to_utf8(in.data(), n, b.data());
                REQUIRE(w2 == want2.size());
                REQUIRE(b.substr(0, w2) == want2);
                // the contract reserves 3*n bytes (cp1252 output length is not known in advance): nothing may be written past them
                REQUIRE(b.find_first_not_of('\xAB', 3 * n) == std::string::npos);
            }
        }
        // every byte value at every position of a 70-byte block (covers every lane of every vector width)
        for (int v = 0; v < 256; ++v) {
            for (std::size_t pos = 0; pos < 70; ++pos) {
                std::vector<std::uint8_t> in = sample(g, 70, 1);
                in[pos] = static_cast<std::uint8_t>(v);
                std::string a(ce::simd::latin1_utf8_length(in.data(), in.size()), '\0');
                ce::simd::latin1_to_utf8(in.data(), in.size(), a.data());
                REQUIRE(a == ref_latin1(in));
                std::string b(3 * in.size(), '\0');
                b.resize(ce::simd::cp1252_to_utf8(in.data(), in.size(), b.data()));
                REQUIRE(b == ref_cp1252(in));
            }
        }
        // large buffers
        for (std::size_t n : {4096u, 100003u, 1u << 20}) {
            const auto in = sample(g, n, 1);
            std::string a(ce::simd::latin1_utf8_length(in.data(), n), '\0');
            ce::simd::latin1_to_utf8(in.data(), n, a.data());
            REQUIRE(a == ref_latin1(in));
        }
    }
    ce::simd::isa_reset();
    REQUIRE(isas >= 1);
}

// Windows-1252 text with clusters of C1 bytes (0x80..0x9F): the vector paths hand 64- or 256-byte windows to the table loop. Lengths
// that straddle those windows, clusters at every offset, densities from one stray byte to all-C1, and guard bytes past the 3*n reserve.
TEST_CASE("Windows-1252 with clustered C1 bytes equals the reference on every ISA and window size") {
    std::mt19937_64 g(7);
    for (const auto isa : {ce::simd::Isa::Scalar, ce::simd::Isa::Avx2, ce::simd::Isa::Avx512, ce::simd::Isa::Neon}) {
        if (!ce::simd::isa_force(isa)) continue;
        INFO("isa " << ce::simd::isa_name(isa));
        for (std::size_t n : {63u, 64u, 65u, 127u, 128u, 191u, 255u, 256u, 257u, 300u, 319u, 320u, 321u, 511u, 512u, 513u, 700u, 1025u}) {
            for (unsigned c1_per_1000 : {0u, 1u, 10u, 50u, 250u, 1000u}) {
                for (int rep = 0; rep < 4; ++rep) {
                    std::vector<std::uint8_t> in(n);
                    for (auto &b : in) {
                        const unsigned r = static_cast<unsigned>(g() % 1000);
                        b = r < c1_per_1000 ? static_cast<std::uint8_t>(0x80 + g() % 32)
                                            : (g() % 4 == 0 ? static_cast<std::uint8_t>(0xa0 + g() % 96) : static_cast<std::uint8_t>(g() % 128));
                    }
                    if (rep == 3 && n > 70) for (std::size_t k = 60; k < 70; ++k) in[k] = static_cast<std::uint8_t>(0x80 + k % 32); // a cluster at a window edge
                    const std::string want = ref_cp1252(in);
                    std::string b(3 * n + 64, '\xAB');
                    const std::size_t w = ce::simd::cp1252_to_utf8(in.data(), n, b.data());
                    REQUIRE(w == want.size());
                    REQUIRE(b.substr(0, w) == want);
                    REQUIRE(b.find_first_not_of('\xAB', 3 * n) == std::string::npos);
                    const std::string want1 = ref_latin1(in);
                    std::string a(want1.size() + 64, '\xAB');
                    REQUIRE(ce::simd::latin1_to_utf8(in.data(), n, a.data()) == want1.size());
                    REQUIRE(a.substr(0, want1.size()) == want1);
                    REQUIRE(a.find_first_not_of('\xAB', want1.size()) == std::string::npos);
                }
            }
        }
    }
    ce::simd::isa_reset();
}
