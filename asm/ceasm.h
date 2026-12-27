// Hand-written x86-64 assembly twins (epub_x86.S) of the convert kernels of src_EpubEngine/src/core/simd.cpp.
#pragma once
#include <cstddef>
#include <cstdint>
extern "C" {
std::size_t ceasm_latin1_avx2(const std::uint8_t* in, std::size_t n, char* out, std::size_t out_cap);
std::size_t ceasm_cp1252_avx2(const std::uint8_t* in, std::size_t n, char* out, std::size_t out_cap);
std::size_t ceasm_latin1_avx512(const std::uint8_t* in, std::size_t n, char* out, std::size_t out_cap);
std::size_t ceasm_cp1252_avx512(const std::uint8_t* in, std::size_t n, char* out, std::size_t out_cap);
}
