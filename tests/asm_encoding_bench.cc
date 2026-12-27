// asm_encoding_bench -- assembly against the intrinsic kernels of simd.cpp, 1 MiB inputs of three text mixes. MB/s of input, median of 9 x >= 40 ms.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "simd.cpp"
#include "ceasm.h"

using namespace ce::simd;
using Clock = std::chrono::steady_clock;
template <class F> static double mbs(F f, std::size_t bytes) {
    std::vector<double> v;
    for (int r = 0; r < 9; ++r) {
        long it = 0; const auto t0 = Clock::now(); double el;
        do { for (int i = 0; i < 4; ++i) f(); it += 4; el = std::chrono::duration<double>(Clock::now() - t0).count(); } while (el < 0.040);
        v.push_back((double)bytes * (double)it / el / 1e6);
    }
    std::sort(v.begin(), v.end());
    return v[4];
}
int main() {
    std::mt19937_64 g(5);
    struct Mx { const char* name; unsigned hi, c1; };
    for (const std::size_t N : {std::size_t(4096), std::size_t(1) << 20})
    for (const Mx m : {Mx{"text few accents (3%, C1 0.1%)", 30, 1}, Mx{"text many accents (30%, C1 0.5%)", 300, 5}, Mx{"25% C1 bytes", 250, 250}}) {
        std::vector<std::uint8_t> in(N);
        for (auto& b : in) { const unsigned r = (unsigned)(g() % 1000); b = r < m.c1 ? (std::uint8_t)(0x80 + g() % 32) : r < m.c1 + m.hi ? (std::uint8_t)(0xA0 + g() % 96) : (std::uint8_t)(g() % 128); }
        const std::size_t cap = N + count_high_scalar(in.data(), N);
        std::vector<char> out(3 * N + 64);
        auto row = [&](const char* k, double a, double b) { std::printf("%-8s %-8s %-32s | intrinsics %8.0f MB/s | asm %8.0f MB/s | x%.3f\n", k, N == 4096 ? "4 KiB" : "1 MiB", m.name, a, b, b / a); };
        if (isa_available(Isa::Avx2)) {
            row("latin1 a2", mbs([&] { convert_avx2<false>(in.data(), N, out.data(), cap); }, N), mbs([&] { ceasm_latin1_avx2(in.data(), N, out.data(), cap); }, N));
            row("cp1252 a2", mbs([&] { convert_avx2<true>(in.data(), N, out.data(), 3 * N); }, N), mbs([&] { ceasm_cp1252_avx2(in.data(), N, out.data(), 3 * N); }, N));
        }
        if (isa_available(Isa::Avx512)) {
            row("latin1 a5", mbs([&] { convert_avx512<false>(in.data(), N, out.data(), cap); }, N), mbs([&] { ceasm_latin1_avx512(in.data(), N, out.data(), cap); }, N));
            row("cp1252 a5", mbs([&] { cp1252_avx512(in.data(), N, out.data()); }, N), mbs([&] { ceasm_cp1252_avx512(in.data(), N, out.data(), 3 * N); }, N));
        }
    }
}
