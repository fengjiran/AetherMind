#ifndef AETHERMIND_BACKEND_CPU_KERNELS_DOT_PRODUCT_H
#define AETHERMIND_BACKEND_CPU_KERNELS_DOT_PRODUCT_H

/// @file dot_product.h
/// @brief Internal CPU FP32 dot-product primitives.
///
/// Unit K strides use the AVX2/FMA core when both CPU features are effective.
/// Non-unit K strides use the scalar core. Callers may include this header
/// on any platform.

#include "aethermind/base/macros.h"

#include <cstddef>

namespace aethermind::cpu {

/// @brief Computes `result = sum(a[i] * b[i])` over `n` elements.
///
/// Returns `+0.0F` when `n == 0`. `a` and `b` must each point to at least
/// `n` readable floats; no alignment is required, and `a` and `b` may alias
/// each other.
AM_NODISCARD float DotProductF32(const float* a, const float* b, std::size_t n) noexcept;

/// @brief Computes `sum_k lhs[k * lhs_k_stride] * rhs[k * rhs_k_stride]`.
///
/// K strides are positive and count float elements. When `n != 0`, the caller
/// guarantees that both last-element offsets `(n - 1) * k_stride` are
/// representable and the accessed elements are readable. The inputs may alias.
/// A zero length returns `+0.0F` without accessing the inputs.
AM_NODISCARD float DotProductF32(const float* lhs, const float* rhs, std::size_t n,
                                 std::size_t lhs_k_stride, std::size_t rhs_k_stride) noexcept;

/// @brief Computes `out[t] = sum_k lhs[k] * rhs[t * rhs_stride + k]` for
///        `t` in `[0, num_targets)`.
///
/// Computes one GEMM output row from a shared `lhs` row and `num_targets`
/// K-contiguous `rhs` rows. `rhs_stride` is in
/// elements; each target row is `rhs + t * rhs_stride` and must hold `n`
/// readable floats (target rows may overlap reads). `out` must hold at
/// least `num_targets` writable floats. With `n == 0` every target is
/// written `+0.0F`; with `num_targets == 0` the call is a no-op.
void DotProductF32MultiTarget(const float* lhs, const float* rhs, std::size_t n,
                              std::size_t num_targets, std::size_t rhs_stride,
                              float* out) noexcept;

/// @brief Computes `out[t] = sum_k lhs[k * lhs_k_stride] * rhs[t * rhs_stride + k * rhs_k_stride]`.
///
/// All strides count float elements. The K strides are positive and the RHS
/// target stride may be zero. When both counts are nonzero, the caller
/// guarantees that the LHS and RHS offsets, including
/// `(num_targets - 1) * rhs_stride + (n - 1) * rhs_k_stride` for the last RHS
/// element, are representable and all addressed elements are readable.
/// RHS targets may share input elements. The output is contiguous
/// and holds `num_targets` writable floats. With a non-unit K stride, outputs
/// are stored in target order so writes that alias an input are visible to
/// later targets. Zero length writes `+0.0F` to every target without accessing
/// the inputs. Zero targets accesses neither the inputs nor the output.
void DotProductF32MultiTarget(const float* lhs, const float* rhs, std::size_t n,
                              std::size_t num_targets, std::size_t rhs_stride,
                              std::size_t lhs_k_stride, std::size_t rhs_k_stride,
                              float* out) noexcept;

} // namespace aethermind::cpu

#endif // AETHERMIND_BACKEND_CPU_KERNELS_DOT_PRODUCT_H
