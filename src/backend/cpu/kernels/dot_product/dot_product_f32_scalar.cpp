#include "aethermind/base/byte_address_range.h"
#include "dot_product_internal.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace aethermind::cpu::detail {
namespace {

#if defined(__GNUC__) || defined(__clang__)
constexpr std::size_t kTargetBlock = 4;

bool OutputOverlapsInput(const float* lhs, const float* rhs, std::size_t n,
                         std::size_t num_targets, std::size_t rhs_stride, const float* out) noexcept {
    const auto address = [](const float* ptr) { return reinterpret_cast<std::uintptr_t>(ptr); };
    const ByteAddressRange output{address(out), address(out + num_targets)};
    const float* last_row = rhs + (num_targets - 1) * rhs_stride;
    return ByteRangesOverlap(output, {address(lhs), address(lhs + n)}) ||
           ByteRangesOverlap(output, {address(rhs), address(last_row + n)});
}

using FloatBlock = float __attribute__((vector_size(kScalarDotProductLanes * sizeof(float))));

FloatBlock LoadBlock(const float* input) noexcept {
    FloatBlock block;
    std::memcpy(&block, input, sizeof(block));
    return block;
}

template<std::size_t Targets>
void DotProductF32TargetBlock(const float* lhs, const float* rhs, std::size_t n,
                              std::size_t rhs_stride, float* out) noexcept {
    std::array<const float*, Targets> rows; // NOLINT
    std::array<FloatBlock, Targets> sums{};
    for (std::size_t t = 0; t < Targets; ++t) {
        rows[t] = rhs + t * rhs_stride;
    }

    const std::size_t num_blocks = n / kScalarDotProductLanes;
    for (std::size_t block = 0; block < num_blocks; ++block) {
        const std::size_t i = block * kScalarDotProductLanes;
        const FloatBlock input = LoadBlock(lhs + i);
        for (std::size_t t = 0; t < Targets; ++t) {
            sums[t] += input * LoadBlock(rows[t] + i);
        }
    }

    // Keep the single-target reduction order for each output.
    std::array<float, Targets> results;
    for (std::size_t t = 0; t < Targets; ++t) {
        results[t] = (sums[t][0] + sums[t][1]) + (sums[t][2] + sums[t][3]);
    }

    const std::size_t tail_begin = num_blocks * kScalarDotProductLanes;
    const std::size_t tail_size = n % kScalarDotProductLanes;
    for (std::size_t i = 0; i < tail_size; ++i) {
        const float input = lhs[tail_begin + i];
        for (std::size_t t = 0; t < Targets; ++t) {
            results[t] += input * rows[t][tail_begin + i];
        }
    }
    std::copy(results.begin(), results.end(), out);
}
#endif

} // namespace

#if defined(__GNUC__) || defined(__clang__)
void DotProductF32MultiTargetContiguousScalar(const float* lhs, const float* rhs, std::size_t n,
                                              std::size_t num_targets, std::size_t rhs_stride, float* out) noexcept {
    std::size_t t = 0;
    // Output writes that overlap an input must remain visible to later targets.
    if (num_targets >= 2 && n >= kScalarDotProductLanes && !OutputOverlapsInput(lhs, rhs, n, num_targets, rhs_stride, out)) {
        for (const std::size_t block_end = num_targets - num_targets % kTargetBlock; t < block_end; t += kTargetBlock) {
            DotProductF32TargetBlock<kTargetBlock>(lhs, rhs + t * rhs_stride, n, rhs_stride, out + t);
        }

        if (num_targets - t >= 2) {
            DotProductF32TargetBlock<2>(lhs, rhs + t * rhs_stride, n, rhs_stride, out + t);
            t += 2;
        }
    }
    DotProductF32ScalarTargetRange(lhs, rhs, n, t, num_targets, rhs_stride, out);
}
#endif

} // namespace aethermind::cpu::detail
