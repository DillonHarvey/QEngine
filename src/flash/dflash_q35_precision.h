#pragma once
#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace q35_dflash {
enum class Precision { bf16, int8 };
inline Precision parse_precision(std::string_view value) {
    if (value == "bf16") return Precision::bf16;
    if (value == "int8") return Precision::int8;
    throw std::invalid_argument("Q35 DFlash2 precision must be bf16 or int8");
}
constexpr const char* precision_name(Precision value) {
    return value == Precision::int8 ? "int8" : "bf16";
}
// Exact payload allocation, excluding KV, activations, allocator rounding,
// loading scratch and output head. INT8 quantizes only the context FC and
// Q/K/V/O + gate/up/down matrices. Dynamic convolution projections, norm,
// selector projection and both selector codebooks stay BF16.
constexpr std::size_t kBf16WeightBytes = 790317568;
constexpr std::size_t kInt8Elements = std::size_t(2048)*5*2048 +
    5*(std::size_t(2048)*2048*2 + std::size_t(256)*2048*2 + std::size_t(6144)*2048*3);
constexpr std::size_t kInt8ScaleBytes = kInt8Elements / 128 * 2;
constexpr std::size_t expected_weight_bytes(Precision value) {
    return value == Precision::int8 ? kBf16WeightBytes-kInt8Elements+kInt8ScaleBytes : kBf16WeightBytes;
}
static_assert(kInt8Elements == 256901120);
static_assert(expected_weight_bytes(Precision::int8) == 537430528);
} // namespace q35_dflash
