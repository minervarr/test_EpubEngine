// simd_encoding_bench (not a test): MB/s of the Latin-1 and Windows-1252 to UTF-8 kernels (ce/simd.hpp) for every ISA this
// machine can run, and the ratio to the scalar path. Standalone: it needs only src/core/simd.cpp, so it also builds for
// Android (NDK) and runs on a phone. Median of 9 repetitions of >= 30 ms.
//   c++ -O2 -std=c++17 -I src_EpubEngine/include simd_encoding_bench.cc src_EpubEngine/src/core/simd.cpp
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "ce/simd.hpp"

using Clock = std::chrono::steady_clock;

template <class F>
static double median_mbs(F f, std::size_t bytes) {
    std::vector<double> v;
    for (int rep = 0; rep < 9; ++rep) {
        long it = 0;
        const auto t0 = Clock::now();
        double el;
        do {
            for (int i = 0; i < 8; ++i) f();
            it += 8;
            el = std::chrono::duration<double>(Clock::now() - t0).count();
        } while (el < 0.030);
        v.push_back((double)bytes * (double)it / el / 1e6);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    using ce::simd::Isa;
    std::mt19937_64 g(5);
    const std::size_t N = 1 << 20;
    // pct_hi: bytes in 0xA0..0xFF (accented letters); pct_c1: bytes in 0x80..0x9F (Windows-1252 quotes, dashes, euro: rare in text)
    struct Mix { const char* name; unsigned pct_hi_x10, pct_c1_x10; };
    for (const Mix mix : {Mix{"text, few accents (3%, C1 0.1%)", 30, 1}, Mix{"text, many accents (30%, C1 0.5%)", 300, 5},
                          Mix{"WORST CASE: 25% C1 bytes", 250, 250}}) {
        std::vector<std::uint8_t> in(N);
        for (auto& b : in) {
            const unsigned r = (unsigned)(g() % 1000);
            b = r < mix.pct_c1_x10 ? (std::uint8_t)(0x80 + g() % 32)
              : r < mix.pct_c1_x10 + mix.pct_hi_x10 ? (std::uint8_t)(0xA0 + g() % 96) : (std::uint8_t)(g() % 128);
        }
        std::vector<char> out(3 * N + 64);
        for (const char* what : {"latin1", "cp1252"}) {
            double base = 0;
            for (const Isa isa : {Isa::Scalar, Isa::Avx2, Isa::Avx512, Isa::Neon}) {
                if (!ce::simd::isa_force(isa)) continue;
                const bool l1 = what[0] == 'l';
                const double mbs = l1 ? median_mbs([&] { ce::simd::latin1_to_utf8(in.data(), N, out.data()); }, N)
                                      : median_mbs([&] { ce::simd::cp1252_to_utf8(in.data(), N, out.data()); }, N);
                if (isa == Isa::Scalar) base = mbs;
                std::printf("%-34s %-7s %-7s %9.0f MB/s  x%.2f\n", mix.name, what, ce::simd::isa_name(isa), mbs, mbs / base);
            }
        }
    }
    ce::simd::isa_reset();
}
