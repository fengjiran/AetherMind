#ifndef AETHERMIND_BACKEND_CPU_KERNELS_GEMM_GEMM_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_GEMM_GEMM_INTERNAL_H

/// @file gemm_internal.h
/// @brief Backend-internal GEMM arguments, entry declarations and ISA-neutral
///        numeric gates.
///
/// This header is included by translation units compiled without per-ISA flags
/// (scalar and reference GEMMs included), so it must stay ISA-neutral; keep
/// intrinsics and other ISA-specific code in per-ISA internal headers.

#include "aethermind/base/status.h"
#include "aethermind/dtypes/data_type.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace aethermind::cpu::detail {

/// @brief Whether one operand's stride pair is supported by the GEMM contract.
///
/// Every accessed operand must carry exactly one unit stride; a pair of two
/// unit strides is the degenerate case. Binding-time builders reject pairs with
/// two non-unit strides, except for operands an invocation does not access
/// (empty extents or a zero-length reduction).
constexpr bool IsSupportedGemmStridePair(int64_t outer, int64_t inner) noexcept {
    return outer == 1 || inner == 1;
}

/// @brief Whether all three operands' stride pairs are supported.
constexpr bool IsSupportedGemmStridePair(int64_t a_m_stride, int64_t a_k_stride,
                                         int64_t b_k_stride, int64_t b_n_stride,
                                         int64_t c_m_stride, int64_t c_n_stride) noexcept {
    return IsSupportedGemmStridePair(a_m_stride, a_k_stride) &&
           IsSupportedGemmStridePair(b_k_stride, b_n_stride) &&
           IsSupportedGemmStridePair(c_m_stride, c_n_stride);
}

/// @brief Borrowed, pre-validated execution view for one matrix multiplication.
///
/// - `m`/`n`/`k` fix the logical shapes: A=[M,K], B=[K,N], C=[M,N].
/// - `a_m_stride`/`a_k_stride` are A's element strides along M and K;
///   `b_k_stride`/`b_n_stride` and `c_m_stride`/`c_n_stride` are analogous.
/// - Strides are the only storage description; there is no layout or transpose
///   flag. The output is always overwritten, so the contract computes
///   `C = A x B` with no scaling and no accumulation into an existing C.
///
/// The precision-specific entry defines operand formats, accumulation and
/// rounding; the pointers do not imply a dtype or relax alignment and
/// object-access rules. Callers validate dtype, stride-pair support, alias and
/// accessed address ranges, and keep the borrowed storage alive until the
/// invocation completes. Drivers hoist the stride fields into locals at entry,
/// so no field read survives in an inner loop.
struct GemmArgs {
    const std::byte* a{};
    const std::byte* b{};
    std::byte* c{};
    int64_t m{};
    int64_t n{};
    int64_t k{};
    int64_t a_m_stride{};
    int64_t a_k_stride{};
    int64_t b_k_stride{};
    int64_t b_n_stride{};
    int64_t c_m_stride{};
    int64_t c_n_stride{};
};

using GemmKernel = void (*)(const GemmArgs&) noexcept;

static_assert(std::is_trivially_copyable_v<GemmArgs>);
static_assert(alignof(GemmArgs) <= alignof(std::max_align_t));

/// @brief Pre-validated FP32 GEMM whose B operand is an opaque KC=512, NR=16 B-panel.
///
/// `gemm.n` is the output slice width, `weight_n_offset` selects its first
/// logical row in the packed [N,K] weight, and `logical_n`/`n_blocks` describe
/// that complete weight. `gemm.b` and both B strides are unused and must be
/// null and zero; `packed_b` borrows the exact F32 B-panel bytes, not a plain
/// strided RHS.
struct PackedGemmF32Args {
    GemmArgs gemm{};
    const std::byte* packed_b{};
    size_t packed_nbytes{};
    int64_t logical_n{};
    int64_t logical_k{};
    int64_t weight_n_offset{};
    int64_t n_blocks{};
};

/// @brief Pre-validated GEMM parameters for same-type FP16 or BF16 operands.
///
/// `operand_dtype` describes both inputs. The output is either that dtype or
/// FP32. Drivers accumulate in FP32 and convert the complete sum at writeback.
/// The operands are byte-addressed and may be unaligned. As with GemmArgs,
/// callers validate shape, strides, ranges, and disjoint output storage.
struct GemmA16B16Args {
    GemmArgs gemm{};
    DataType operand_dtype{};
    DataType output_dtype{};
};

/// @brief Largest |input| over `k` elements.
///
/// Non-finite inputs report +inf so the reduction gate below rejects the
/// associated tile.
inline float GemmInputMagnitude(const float* input, int64_t k) noexcept {
    float magnitude = 0.0f;
    for (int64_t i = 0; i < k; ++i) {
        if (!std::isfinite(input[i])) {
            return std::numeric_limits<float>::infinity();
        }
        magnitude = std::max(magnitude, std::fabs(input[i]));
    }
    return magnitude;
}

/// @brief Whether every partial sum of a K-long FP32 reduction stays finite.
///
/// Bounding the sum of absolute products also bounds every scalar/SIMD partial
/// sum. Extreme inputs retain the reference's overflow semantics.
inline bool GemmReductionMagnitudeIsSafe(float lhs_magnitude, float rhs_magnitude,
                                         int64_t k) noexcept {
    return std::isfinite(lhs_magnitude) && std::isfinite(rhs_magnitude) &&
           static_cast<double>(lhs_magnitude) * static_cast<double>(rhs_magnitude) *
                           static_cast<double>(k) <=
                   static_cast<double>(std::numeric_limits<float>::max()) * 0.5;
}

/// @brief Tests a contiguous BF16 segment for safe VDPBF16PS execution.
/// Rejected segments require the reference path to preserve gradual underflow
/// and the FP32 product and accumulation semantics.
bool IsBf16NativeDotProductSafe(const std::byte* lhs,
                                const std::byte* rhs,
                                int64_t element_count) noexcept;

// Validation responsibilities:
// - plain FP32 entries consume caller-validated GemmArgs and write the result
//   directly; SelectF32RhsContiguityAvx2 (gemm_a32_b32_policy.h) picks the layout entry;
// - packed-B checked entries: validate PackedGemmF32Args (dimensions, n_blocks,
//   byte size, artifact alignment) once before choosing a driver.

/// @brief Runs the scalar FP32 reference GEMM.
///
/// The direct RunGemmA32B32* entries interpret accessed operands as naturally aligned
/// float storage; byte pointers do not admit F16/BF16 or unaligned scalar
/// accesses. A zero `m` or `n` is a no-op. A zero `k` writes `+0.0F` to every
/// output element without reading `lhs` or `rhs`.
void RunGemmA32B32Ref(const GemmArgs& args) noexcept;

/// @brief Runs the scalar-optimized FP32 GEMM candidate.
///
/// This candidate intentionally remains separate from the double-accumulation
/// reference oracle. It specializes pre-validated M=1, small-M, and generic-M
/// cases with unit-stride lhs K, unit-stride output N, and either contiguous
/// RHS K or N. Every other reference-legal layout falls back to
/// RunGemmA32B32Ref. The N-contiguous driver interleaves N tiles within K
/// panels, carrying ascending-K FP32 sums through bounded stack storage and
/// partial output; the first panel overwrites output without reading it.
/// It uses no intrinsics or heap allocation.
void RunGemmA32B32Scalar(const GemmArgs& args) noexcept;

/// @brief Runs the double-accumulation oracle over the KC=512, NR=16 packed-B layout.
Status RunGemmA32B32PackedBReference(const PackedGemmF32Args& args) noexcept;

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
/// @brief Runs the K-contiguous RHS AVX2/FMA FP32 GEMM over the complete output.
///
/// Requires positive M, N and K and unit lhs K, rhs K and output N strides;
/// the caller guarantees validated storage and AVX2/FMA availability. The
/// entry selects the K-contiguous strategy from the actual extents and covers
/// every M and N tail itself.
void RunGemmA32B32RhsKContigAvx2(const GemmArgs& args) noexcept;

/// @brief Runs the N-contiguous RHS AVX2/FMA FP32 GEMM over the complete output.
///
/// Requires positive M, N and K and unit lhs K, rhs N and output N strides.
/// The plan selects exact-row tiny-M tiles for small M, the 16-column panel
/// core for multi-row inputs, or the masked tail for narrow N; each strategy
/// covers the remaining N columns itself.
void RunGemmA32B32RhsNContigAvx2(const GemmArgs& args) noexcept;

/// @brief Attempts F32 x BF16 computation without allocating or narrowing A.
/// @return False requests full reference recomputation, including any output
///         already written; callers must guarantee disjoint input/weight/output.
bool TryRunGemmA32Bf16Avx2Fma(const GemmArgs& args) noexcept;

#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
/// @brief Same attempt contract for F32 x F16; requires AVX2/FMA/F16C.
bool TryRunGemmA32F16Avx2Fma(const GemmArgs& args) noexcept;
#endif

/// @brief Runs the AVX2 scan or blocked consumer for packed-B, with fallback.
Status RunGemmA32B32PackedB(const PackedGemmF32Args& args) noexcept;

/// @brief AVX2 packed-B scan driver, including partial N and arbitrary M.
Status RunGemmA32B32PackedBScan(const PackedGemmF32Args& args) noexcept;

/// @brief AVX2 packed-B blocked prefill driver with scan fallback.
Status RunGemmA32B32PackedBBlocked(const PackedGemmF32Args& args) noexcept;

#endif

/// @brief Ascending-K reference with separate FP32 multiplication and addition.
/// Empty output is a no-op. Zero K writes positive zero without reading A or B.
Status RunGemmA16B16Reference(const GemmA16B16Args& args) noexcept;

#if defined(A16_HAS_AVX2_FMA_KERNEL)
/// @brief AVX2 widening driver for both operand types.
/// Blocked shapes retain FP32 partial sums across K panels. Incompatible input
/// strides and exceptional blocked inputs fall back to the reference.
Status RunGemmA16B16Avx2Fma(const GemmA16B16Args& args) noexcept;
#endif

#if defined(A16_HAS_AVX512BF16_KERNEL)
/// @brief Native BF16 dot product with FP32 accumulation and safety fallback.
Status RunGemmA16B16Avx512Bf16(const GemmA16B16Args& args) noexcept;
#endif

#if defined(A16_HAS_AVX512FP16_KERNEL)
/// @brief FP16 widening and FP32 FMA on the AVX-512 FP16 path.
Status RunGemmA16B16Avx512Fp16(const GemmA16B16Args& args) noexcept;
#endif

} // namespace aethermind::cpu::detail

#endif // AETHERMIND_BACKEND_CPU_KERNELS_GEMM_GEMM_INTERNAL_H
