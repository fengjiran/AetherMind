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

/// @brief Storage order shared by all three operands of one matrix multiplication.
///
/// The enumerator values are pinned to `CBLAS_LAYOUT` so a boundary adapter can
/// reinterpret a CBLAS value in place and so a dumped value reads against the
/// BLAS documentation. The names stay distinct from the CBLAS ones because this
/// is a scoped enum, not because of any clash risk. The `static_assert`s below
/// are what actually enforce the alignment.
enum class GemmLayout : int32_t {
    kRowMajor = 101,
    kColMajor = 102
};

/// @brief Whether an operand is stored in its logical shape or in its transpose.
///
/// Values are pinned to `CBLAS_TRANSPOSE` for the same reason as `GemmLayout`.
enum class GemmTranspose : int32_t {
    kNoTrans = 111,
    kTrans = 112,
    kConjTrans = 113
};

// Pin the CBLAS alignment at compile time: renumbering either enum breaks the
// build instead of silently invalidating a reinterpretation boundary.
static_assert(static_cast<int32_t>(GemmLayout::kRowMajor) == 101);
static_assert(static_cast<int32_t>(GemmLayout::kColMajor) == 102);
static_assert(static_cast<int32_t>(GemmTranspose::kNoTrans) == 111);
static_assert(static_cast<int32_t>(GemmTranspose::kTrans) == 112);
static_assert(static_cast<int32_t>(GemmTranspose::kConjTrans) == 113);

/// @brief Whether an operand's storage order matches its logical row-major order.
///
/// `NoTrans` keeps the logical shape and `Trans` stores its transpose, so
/// `Row+NoTrans` and `Col+Trans` describe the same memory, as do `Row+Trans`
/// and `Col+NoTrans`. This is the only distinction the stride accessors need.
constexpr bool IsLogicalRowMajor(GemmLayout layout, GemmTranspose trans) noexcept {
    return (layout == GemmLayout::kRowMajor) == (trans == GemmTranspose::kNoTrans);
}

/// @brief Smallest legal `lda` for a logical `[m, k]` operand.
///
/// The bound is `max(1, inner length of the stored leading axis)`. `trans`
/// selects the stored shape (`[m, k]` untransposed, `[k, m]` transposed), and
/// `layout` selects which stored axis is the leading one: row storage bounds it
/// by the stored columns, column storage by the stored rows.
///
/// Declared before `GemmArgs` for the same reason as `IsLogicalRowMajor`.
constexpr int64_t MinLda(GemmLayout layout, GemmTranspose trans_a, int64_t m, int64_t k) noexcept {
    const bool no_trans = trans_a == GemmTranspose::kNoTrans;
    const int64_t stored_rows = no_trans ? m : k;
    const int64_t stored_cols = no_trans ? k : m;
    return std::max<int64_t>(1, layout == GemmLayout::kRowMajor ? stored_cols : stored_rows);
}

/// @brief Smallest legal `ldb` for a logical `[k, n]` operand. See `MinLda`.
constexpr int64_t MinLdb(GemmLayout layout, GemmTranspose trans_b, int64_t k, int64_t n) noexcept {
    const bool no_trans = trans_b == GemmTranspose::kNoTrans;
    const int64_t stored_rows = no_trans ? k : n;
    const int64_t stored_cols = no_trans ? n : k;
    return std::max<int64_t>(1, layout == GemmLayout::kRowMajor ? stored_cols : stored_rows);
}

/// @brief Smallest legal `ldc` for the logical `[m, n]` output.
///
/// The output carries no transposition flag, so `layout` alone selects the
/// bound.
constexpr int64_t MinLdc(GemmLayout layout, int64_t m, int64_t n) noexcept {
    return std::max<int64_t>(1, layout == GemmLayout::kRowMajor ? n : m);
}

/// @brief Whether one operand's stride pair fits a single leading dimension.
///
/// Each operand of the contract carries exactly one leading dimension, so a
/// pair with two non-unit strides has nothing to name it with. A pair with two
/// unit strides is the degenerate case: the leading dimension is 1 and the
/// resolution below round-trips it unchanged, so it stays expressible.
constexpr bool IsLeadingDimensionExpressible(int64_t leading, int64_t inner) noexcept {
    return leading == 1 || inner == 1;
}

/// @brief Whether all three operands' stride pairs fit one contract.
constexpr bool IsLeadingDimensionExpressible(int64_t a_m_stride, int64_t a_k_stride,
                                             int64_t b_k_stride, int64_t b_n_stride,
                                             int64_t c_m_stride,
                                             int64_t c_n_stride) noexcept {
    return IsLeadingDimensionExpressible(a_m_stride, a_k_stride) &&
           IsLeadingDimensionExpressible(b_k_stride, b_n_stride) &&
           IsLeadingDimensionExpressible(c_m_stride, c_n_stride);
}

/// @brief Borrowed, pre-validated BLAS contract for one matrix multiplication.
///
/// Field order mirrors `cblas_sgemm`: layout, transa, transb, m, n, k, alpha,
/// a, lda, b, ldb, beta, c, ldc.
///
/// - `m`/`n`/`k` fix the LOGICAL shapes: op(A)=[M,K], op(B)=[K,N], C=[M,N].
/// - `trans_a`/`trans_b` fix the STORED shapes; they never move data.
/// - `layout` fixes the STORAGE ORDER of all three matrices at once:
///   Row -> x[p*ld+q], Col -> x[p+q*ld]. It does not fix the stored shape.
/// - `lda`/`ldb`/`ldc` are element pitches along the stored leading axis; the
///   non-leading stride is implicitly 1.
///
/// `alpha`/`beta` are part of the contract but only (1, 0) is implemented;
/// ValidateGemmArgs rejects every other combination. `kConjTrans` is rejected
/// outright rather than silently treated as `kTrans`.
///
/// The precision-specific entry defines operand formats, accumulation and
/// rounding; the pointers do not imply a dtype or relax alignment and
/// object-access rules. Callers validate dtype, alias and accessed address
/// ranges, and keep the borrowed storage alive until the invocation completes.
struct GemmArgs {
    GemmLayout layout = GemmLayout::kRowMajor;
    GemmTranspose trans_a = GemmTranspose::kNoTrans;
    GemmTranspose trans_b = GemmTranspose::kNoTrans;
    int64_t m{};
    int64_t n{};
    int64_t k{};
    float alpha = 1.0F;
    const std::byte* a{};
    int64_t lda{};
    const std::byte* b{};
    int64_t ldb{};
    float beta = 0.0F;
    std::byte* c{};
    int64_t ldc{};

    /// Execution strides are pure functions of (layout, trans, ld). Storing
    /// them as fields would create a second source of truth that can diverge
    /// from `lda`/`ldb`/`ldc`. Drivers hoist these into locals at entry so no
    /// accessor call survives in an inner loop.
    AM_NODISCARD constexpr int64_t a_m_stride() const noexcept {
        return IsLogicalRowMajor(layout, trans_a) ? lda : 1;
    }

    AM_NODISCARD constexpr int64_t a_k_stride() const noexcept {
        return IsLogicalRowMajor(layout, trans_a) ? 1 : lda;
    }

    AM_NODISCARD constexpr int64_t b_k_stride() const noexcept {
        return IsLogicalRowMajor(layout, trans_b) ? ldb : 1;
    }

    AM_NODISCARD constexpr int64_t b_n_stride() const noexcept {
        return IsLogicalRowMajor(layout, trans_b) ? 1 : ldb;
    }

    AM_NODISCARD constexpr int64_t c_m_stride() const noexcept {
        return layout == GemmLayout::kRowMajor ? ldc : 1;
    }

    AM_NODISCARD constexpr int64_t c_n_stride() const noexcept {
        return layout == GemmLayout::kRowMajor ? 1 : ldc;
    }
};

static_assert(std::is_trivially_copyable_v<GemmArgs>);
static_assert(alignof(GemmArgs) <= alignof(std::max_align_t));

namespace gemm_contract_assert {

// Bring the real enumerator names into scope: the assertions stay short
// without introducing an alias layer beside the enum definitions.
using enum GemmLayout;
using enum GemmTranspose;

constexpr GemmArgs MakeArgs(GemmLayout layout, GemmTranspose trans_a, GemmTranspose trans_b,
                            int64_t lda, int64_t ldb, int64_t ldc) noexcept {
    GemmArgs args{};
    args.layout = layout;
    args.trans_a = trans_a;
    args.trans_b = trans_b;
    args.lda = lda;
    args.ldb = ldb;
    args.ldc = ldc;
    return args;
}

/// Whether two contracts resolve to the same A and B strides. The output is
/// excluded on purpose: it has no transposition flag, so switching the global
/// layout always changes its strides.
constexpr bool SameOperandStrides(GemmLayout l1, GemmTranspose ta1, GemmTranspose tb1,
                                  GemmLayout l2, GemmTranspose ta2, GemmTranspose tb2) noexcept {
    const GemmArgs x = MakeArgs(l1, ta1, tb1, 7, 9, 11);
    const GemmArgs y = MakeArgs(l2, ta2, tb2, 7, 9, 11);
    return x.a_m_stride() == y.a_m_stride() && x.a_k_stride() == y.a_k_stride() &&
           x.b_k_stride() == y.b_k_stride() && x.b_n_stride() == y.b_n_stride();
}

// ---- Contract table assertions -------------------------------------------
// The three tables below pin every (layout, trans) cell of the operand mapping
// and every leading-dimension lower bound at compile time. The leading
// dimensions take distinct values per operand, so a swapped accessor fails.
// `Row+NoTrans` and `Col+Trans` describe the same memory for A and B; the
// output is not symmetric because it carries no transposition flag.

// A（logical [M,K]）
static_assert(MakeArgs(kRowMajor, kNoTrans, kNoTrans, 7, 0, 0).a_m_stride() == 7);
static_assert(MakeArgs(kRowMajor, kNoTrans, kNoTrans, 7, 0, 0).a_k_stride() == 1);
static_assert(MakeArgs(kRowMajor, kTrans, kNoTrans, 7, 0, 0).a_m_stride() == 1);
static_assert(MakeArgs(kRowMajor, kTrans, kNoTrans, 7, 0, 0).a_k_stride() == 7);
static_assert(MakeArgs(kColMajor, kNoTrans, kNoTrans, 7, 0, 0).a_m_stride() == 1);
static_assert(MakeArgs(kColMajor, kNoTrans, kNoTrans, 7, 0, 0).a_k_stride() == 7);
static_assert(MakeArgs(kColMajor, kTrans, kNoTrans, 7, 0, 0).a_m_stride() == 7);
static_assert(MakeArgs(kColMajor, kTrans, kNoTrans, 7, 0, 0).a_k_stride() == 1);

// B（logical [K,N]）
static_assert(MakeArgs(kRowMajor, kNoTrans, kNoTrans, 0, 9, 0).b_k_stride() == 9);
static_assert(MakeArgs(kRowMajor, kNoTrans, kNoTrans, 0, 9, 0).b_n_stride() == 1);
static_assert(MakeArgs(kRowMajor, kNoTrans, kTrans, 0, 9, 0).b_k_stride() == 1);
static_assert(MakeArgs(kRowMajor, kNoTrans, kTrans, 0, 9, 0).b_n_stride() == 9);
static_assert(MakeArgs(kColMajor, kNoTrans, kNoTrans, 0, 9, 0).b_k_stride() == 1);
static_assert(MakeArgs(kColMajor, kNoTrans, kNoTrans, 0, 9, 0).b_n_stride() == 9);
static_assert(MakeArgs(kColMajor, kNoTrans, kTrans, 0, 9, 0).b_k_stride() == 9);
static_assert(MakeArgs(kColMajor, kNoTrans, kTrans, 0, 9, 0).b_n_stride() == 1);

// B keeps exactly one unit stride under every combination, which is what lets
// the RHS contiguity policy always pick a driver.
static_assert(MakeArgs(kRowMajor, kNoTrans, kNoTrans, 0, 9, 0).b_n_stride() == 1);
static_assert(MakeArgs(kRowMajor, kNoTrans, kTrans, 0, 9, 0).b_k_stride() == 1);
static_assert(MakeArgs(kColMajor, kNoTrans, kNoTrans, 0, 9, 0).b_k_stride() == 1);
static_assert(MakeArgs(kColMajor, kNoTrans, kTrans, 0, 9, 0).b_n_stride() == 1);

// C（logical [M,N], no transposition flag）
static_assert(MakeArgs(kRowMajor, kNoTrans, kNoTrans, 0, 0, 11).c_m_stride() == 11);
static_assert(MakeArgs(kRowMajor, kNoTrans, kNoTrans, 0, 0, 11).c_n_stride() == 1);
static_assert(MakeArgs(kColMajor, kNoTrans, kNoTrans, 0, 0, 11).c_m_stride() == 1);
static_assert(MakeArgs(kColMajor, kNoTrans, kNoTrans, 0, 0, 11).c_n_stride() == 11);

// Leading-dimension lower bounds follow the stored shape.
static_assert(MinLda(kRowMajor, kNoTrans, 2, 3) == 3);
static_assert(MinLda(kRowMajor, kTrans, 2, 3) == 2);
static_assert(MinLda(kColMajor, kNoTrans, 2, 3) == 2);
static_assert(MinLda(kColMajor, kTrans, 2, 3) == 3);
static_assert(MinLda(kRowMajor, kNoTrans, 0, 0) == 1);
static_assert(MinLdb(kRowMajor, kNoTrans, 3, 5) == 5);
static_assert(MinLdb(kRowMajor, kTrans, 3, 5) == 3);
static_assert(MinLdb(kColMajor, kNoTrans, 3, 5) == 3);
static_assert(MinLdb(kColMajor, kTrans, 3, 5) == 5);
static_assert(MinLdc(kRowMajor, 2, 5) == 5);
static_assert(MinLdc(kColMajor, 2, 5) == 2);

// A and B are physically identical across the 2:1 degeneracy; C is not.
static_assert(SameOperandStrides(kRowMajor, kNoTrans, kNoTrans, kColMajor, kTrans, kTrans));
static_assert(SameOperandStrides(kRowMajor, kTrans, kTrans, kColMajor, kNoTrans, kNoTrans));
static_assert(!SameOperandStrides(kRowMajor, kNoTrans, kNoTrans, kRowMajor, kTrans, kTrans));
static_assert(MakeArgs(kRowMajor, kNoTrans, kNoTrans, 7, 9, 11).c_m_stride() == 11);
static_assert(MakeArgs(kRowMajor, kNoTrans, kNoTrans, 7, 9, 11).c_n_stride() == 1);
static_assert(MakeArgs(kColMajor, kTrans, kTrans, 7, 9, 11).c_m_stride() == 1);
static_assert(MakeArgs(kColMajor, kTrans, kTrans, 7, 9, 11).c_n_stride() == 11);

// Leading-dimension expressibility: at most one stride per operand may be
// non-unit, and two unit strides are the degenerate `ld = 1` case.
static_assert(IsLeadingDimensionExpressible(7, 1));
static_assert(IsLeadingDimensionExpressible(1, 9));
static_assert(IsLeadingDimensionExpressible(1, 1));
static_assert(!IsLeadingDimensionExpressible(7, 2));
static_assert(!IsLeadingDimensionExpressible(0, 0));

} // namespace gemm_contract_assert

/// @brief Resolves six element strides into the BLAS contract they describe.
///
/// An operand is logically row-major exactly when its inner stride is 1,
/// independent of the global layout; the layout then decides whether that
/// operand is stored untransposed or transposed. The global layout follows the
/// output, whose unit stride picks row or column major.
///
/// Callers must reject inexpressible combinations with
/// IsLeadingDimensionExpressible before converting; this function assumes them.
constexpr GemmArgs MakeGemmArgsFromStrides(const std::byte* a, const std::byte* b,
                                           std::byte* c, int64_t m, int64_t n, int64_t k,
                                           int64_t a_m_stride, int64_t a_k_stride,
                                           int64_t b_k_stride, int64_t b_n_stride,
                                           int64_t c_m_stride,
                                           int64_t c_n_stride) noexcept {
    const bool row_major = c_n_stride == 1;
    const bool a_logical_row_major = a_k_stride == 1;
    const bool b_logical_row_major = b_n_stride == 1;
    return {.layout = row_major ? GemmLayout::kRowMajor : GemmLayout::kColMajor,
            .trans_a = a_logical_row_major == row_major ? GemmTranspose::kNoTrans : GemmTranspose::kTrans,
            .trans_b = b_logical_row_major == row_major ? GemmTranspose::kNoTrans : GemmTranspose::kTrans,
            .m = m,
            .n = n,
            .k = k,
            .a = a,
            .lda = a_logical_row_major ? a_m_stride : a_k_stride,
            .b = b,
            .ldb = b_logical_row_major ? b_k_stride : b_n_stride,
            .c = c,
            .ldc = row_major ? c_m_stride : c_n_stride};
}

/// @brief Resolves A/C strides into the contract of a packed-B multiplication.
///
/// The B operand lives in `PackedGemmF32Args::packed_b`, so `b`/`ldb` stay
/// empty and the caller never supplies B strides.
constexpr GemmArgs MakePackedGemmArgsFromStrides(const std::byte* a, std::byte* c,
                                                 int64_t m, int64_t n, int64_t k,
                                                 int64_t a_m_stride, int64_t a_k_stride,
                                                 int64_t c_m_stride,
                                                 int64_t c_n_stride) noexcept {
    GemmArgs args = MakeGemmArgsFromStrides(a, nullptr, c, m, n, k, a_m_stride, a_k_stride,
                                            1, 1, c_m_stride, c_n_stride);
    args.b = nullptr;
    args.ldb = 0;
    return args;
}

/// @brief Cold-path validation of one BLAS contract.
///
/// Rejects illegal enums, `kConjTrans`, negative extents, `lda`/`ldb`/`ldc`
/// below their storage-shape lower bounds, and every `(alpha, beta)` other
/// than `(1, 0)`. Pure, noexcept, no allocation; called by binding-time
/// params builders, never on an execution path.
Status ValidateGemmArgs(const GemmArgs& args) noexcept;

/// @brief Pre-validated FP32 GEMM whose B operand is an opaque KC=512, NR=16 B-panel.
///
/// `gemm.n` is the output slice width, `weight_n_offset` selects its first
/// logical row in the packed [N,K] weight, and `logical_n`/`n_blocks` describe
/// that complete weight. `gemm.b` and `gemm.ldb` are unused and must be null
/// and zero; `packed_b` borrows the exact F32 B-panel bytes, not a plain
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
struct GemmA16W16Args {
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
inline bool GemmReductionMagnitudeIsSafe(float input, float weight, int64_t k) noexcept {
    return std::isfinite(input) && std::isfinite(weight) &&
           static_cast<double>(input) * static_cast<double>(weight) * static_cast<double>(k) <=
                   static_cast<double>(std::numeric_limits<float>::max()) * 0.5;
}

/// @brief Tests a contiguous BF16 segment for safe VDPBF16PS execution.
/// Rejected segments require the reference path to preserve gradual underflow
/// and the FP32 product and accumulation semantics.
bool IsBf16NativeDotProductSafe(const std::byte* input,
                                const std::byte* weight,
                                int64_t element_count) noexcept;

// Validation responsibilities:
// - plain FP32 entries consume caller-validated GemmArgs and write the result
//   directly; SelectF32Avx2RhsContiguity (gemm_a32_w32_policy.h) picks the layout entry;
// - packed-B checked entries: validate PackedGemmF32Args (dimensions, n_blocks,
//   byte size, artifact alignment) once before choosing a driver.

/// @brief Runs the scalar FP32 reference GEMM.
///
/// The direct RunGemmA32W32* entries interpret accessed operands as naturally aligned
/// float storage; byte pointers do not admit F16/BF16 or unaligned scalar
/// accesses. A zero `m` or `n` is a no-op. A zero `k` writes `+0.0F` to every
/// output element without reading `lhs` or `rhs`.
void RunGemmA32W32Reference(const GemmArgs& args) noexcept;

/// @brief Runs the scalar-optimized FP32 GEMM candidate.
///
/// This candidate intentionally remains separate from the double-accumulation
/// reference oracle. It specializes pre-validated M=1, small-M, and generic-M
/// cases with unit-stride lhs K, unit-stride output N, and either contiguous
/// RHS K or N. Every other reference-legal layout falls back to
/// RunGemmA32W32Reference. The N-contiguous driver interleaves N tiles within K
/// panels, carrying ascending-K FP32 sums through bounded stack storage and
/// partial output; the first panel overwrites output without reading it.
/// It uses no intrinsics or heap allocation.
void RunGemmA32W32Scalar(const GemmArgs& args) noexcept;

/// @brief Runs the double-accumulation oracle over the KC=512, NR=16 packed-B layout.
Status RunGemmA32W32PackedBReference(const PackedGemmF32Args& args) noexcept;

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
/// @brief Attempts F32 x BF16 computation without allocating or narrowing A.
/// @return False requests full reference recomputation, including any output
///         already written; callers must guarantee disjoint input/weight/output.
bool TryRunGemmA32WBf16Avx2Fma(const GemmArgs& args) noexcept;

#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
/// @brief Same attempt contract for F32 x F16; requires AVX2/FMA/F16C.
bool TryRunGemmA32WF16Avx2Fma(const GemmArgs& args) noexcept;
#endif

/// @brief Runs the AVX2 scan or blocked consumer for packed-B, with fallback.
Status RunGemmA32W32PackedB(const PackedGemmF32Args& args) noexcept;

/// @brief AVX2 packed-B scan driver, including partial N and arbitrary M.
Status RunGemmA32W32PackedBScan(const PackedGemmF32Args& args) noexcept;

/// @brief AVX2 packed-B blocked prefill driver with scan fallback.
Status RunGemmA32W32PackedBBlocked(const PackedGemmF32Args& args) noexcept;

/// @brief Runs the AVX2/FMA FP32 GEMM candidate with compatible fallback.
///
/// The caller must ensure the host supports AVX2 and FMA before invoking this
/// entry point (this primitive performs no capability detection itself). The
/// SIMD paths require nonzero K and unit-stride lhs K and output N.
/// For K-contiguous RHS, small M uses row pairs and a multi-target dot
/// product for an odd row. Larger shapes use transient B packing and a
/// blocked 6x16 microkernel. Eligible N-contiguous RHS shapes use direct
/// vector loads along N. Other layouts delegate to the scalar driver.
void RunGemmA32W32Avx2(const GemmArgs& args) noexcept;

/// @brief Runs the K-contiguous RHS AVX2/FMA FP32 GEMM over the complete output.
///
/// Requires positive M, N and K and unit lhs K, rhs K and output N strides;
/// the caller guarantees validated storage and AVX2/FMA availability. The
/// entry selects the K-contiguous strategy from the actual extents and covers
/// every M and N tail itself.
void RunGemmA32W32KContiguousAvx2(const GemmArgs& args) noexcept;

/// @brief Runs the N-contiguous RHS AVX2/FMA FP32 GEMM over the complete output.
///
/// Requires positive M, N and K and unit lhs K, rhs N and output N strides.
/// The 16-column aligned core runs in the N-contiguous driver and the
/// remaining N columns are completed by the scalar driver.
void RunGemmA32W32NContiguousAvx2(const GemmArgs& args) noexcept;
#endif

/// @brief Ascending-K reference with separate FP32 multiplication and addition.
/// Empty output is a no-op. Zero K writes positive zero without reading A or B.
Status RunGemmA16W16Reference(const GemmA16W16Args& args) noexcept;

#if defined(A16_HAS_AVX2_FMA_KERNEL)
/// @brief AVX2 widening driver for both operand types.
/// Blocked shapes retain FP32 partial sums across K panels. Incompatible input
/// strides and exceptional blocked inputs fall back to the reference.
Status RunGemmA16W16Avx2Fma(const GemmA16W16Args& args) noexcept;
#endif

#if defined(A16_HAS_AVX512BF16_KERNEL)
/// @brief Native BF16 dot product with FP32 accumulation and safety fallback.
Status RunGemmABf16WBf16Avx512Bf16(const GemmA16W16Args& args) noexcept;
#endif

#if defined(A16_HAS_AVX512FP16_KERNEL)
/// @brief FP16 widening and FP32 FMA on the AVX-512 FP16 path.
Status RunGemmAF16WF16Avx512Fp16(const GemmA16W16Args& args) noexcept;
#endif

} // namespace aethermind::cpu::detail

#endif // AETHERMIND_BACKEND_CPU_KERNELS_GEMM_GEMM_INTERNAL_H
