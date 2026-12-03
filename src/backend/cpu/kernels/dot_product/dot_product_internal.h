#ifndef AETHERMIND_BACKEND_CPU_KERNELS_DOT_PRODUCT_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_DOT_PRODUCT_INTERNAL_H

/// @file dot_product_internal.h
/// Internal declarations for the CPU FP32 dot-product cores.
///
/// Exposes the per-ISA cores so tests can exercise each implementation
/// directly and same-ISA kernels can call a core without an extra feature
/// check. Consumers select the core at compile time: per-ISA translation
/// units call DotProductF32Avx2, and ISA-agnostic or strided paths use
/// DotProductF32Scalar. The AVX2 core symbol is available when the library
/// is built with AVX2/FMA enabled.

#include "aethermind/base/macros.h"

#include <cstddef>

namespace aethermind::cpu::detail {

inline constexpr std::size_t kScalarDotProductLanes = 4;

/// @brief Portable FP32 core with four accumulator chains and independent positive K strides in elements.
/// Inlining folds the default unit strides into the contiguous loop.
AM_NODISCARD AM_ALWAYS_INLINE float DotProductF32Scalar(
        const float* lhs, const float* rhs, std::size_t n,
        std::size_t lhs_k_stride = 1, std::size_t rhs_k_stride = 1) noexcept {
    const std::size_t num_blocks = n / kScalarDotProductLanes;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    // Independent chains let the compiler vectorize both multiplication and accumulation.
    for (std::size_t block = 0; block < num_blocks; ++block) {
        const std::size_t i = block * kScalarDotProductLanes;
        sum0 += lhs[i * lhs_k_stride] * rhs[i * rhs_k_stride];
        sum1 += lhs[(i + 1) * lhs_k_stride] * rhs[(i + 1) * rhs_k_stride];
        sum2 += lhs[(i + 2) * lhs_k_stride] * rhs[(i + 2) * rhs_k_stride];
        sum3 += lhs[(i + 3) * lhs_k_stride] * rhs[(i + 3) * rhs_k_stride];
    }

    float sum = (sum0 + sum1) + (sum2 + sum3);
    const std::size_t tail_begin = num_blocks * kScalarDotProductLanes;
    const std::size_t tail_size = n % kScalarDotProductLanes;
    for (std::size_t i = 0; i < tail_size; ++i) {
        const std::size_t k = tail_begin + i;
        sum += lhs[k * lhs_k_stride] * rhs[k * rhs_k_stride];
    }
    return sum;
}

#if defined(DOT_PRODUCT_HAS_AVX2_FMA_KERNEL)
/// @brief AVX2/FMA core: eight 8-wide accumulator chains over 64-element
///        blocks with graded 32/16/8-wide vector tails and a scalar tail.
AM_NODISCARD float DotProductF32Avx2(const float* a, const float* b, std::size_t n) noexcept;
#endif

} // namespace aethermind::cpu::detail

#endif // AETHERMIND_BACKEND_CPU_KERNELS_DOT_PRODUCT_INTERNAL_H
