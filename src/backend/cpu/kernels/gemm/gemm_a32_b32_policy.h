#ifndef AETHERMIND_BACKEND_CPU_KERNELS_GEMM_GEMM_A32_B32_POLICY_H
#define AETHERMIND_BACKEND_CPU_KERNELS_GEMM_GEMM_A32_B32_POLICY_H

/// @file gemm_a32_b32_policy.h
/// @brief ISA-neutral RHS contiguity and blocking policy for the A32B32 AVX2
///        GEMM drivers.
///
/// Pure decisions only: no intrinsics, allocation, Status or host capability
/// checks. Callers must already know AVX2 and FMA are available, so this
/// header stays safe to include from translation units compiled without
/// per-ISA flags.
#include "aethermind/backend/cpu/cpu_packed_weight_layout.h"
#include "gemm_internal.h"

#include <cstdint>

namespace aethermind::cpu::detail {

// Shared N block width, checked against kGemmAvx2NR in the AVX2 driver.
inline constexpr int64_t kF32Avx2NBlock = 16;

// K-contiguous strategy thresholds.
inline constexpr int64_t kF32Avx2RawRowsFullNMaxM = 8;
inline constexpr int64_t kF32Avx2RawRowsBlockedNMinM = 3;
inline constexpr int64_t kF32Avx2RawRowsBlockedNMaxM = 9;
inline constexpr int64_t kF32Avx2RawRowsBlockedNMinK = 128;
inline constexpr int64_t kF32Avx2PackBMacroPanelMinM = 512;
// Bound the K-contiguous raw-row tail B working set by K-panelling once the
// unpaged tail B rows plus A row slice approach the L2 working-set knee.
inline constexpr int64_t kF32Avx2KContigTailPanelBudgetBytes = 768 * 1024;

// N-contiguous tiny-M tile width and exact-row limit.
inline constexpr int64_t kF32Avx2TinyMNBlock = 32;
inline constexpr int64_t kF32Avx2TinyMaxM = 3;

// N-contiguous driver entry thresholds.
inline constexpr int64_t kF32Avx2NContigMinK = 8;
inline constexpr int64_t kF32Avx2NContigMultiRowMinN = 8;
inline constexpr int64_t kF32Avx2NContigSingleRowMinN = 64;

/// @brief Contiguous RHS dimension selected for an F32 AVX2 GEMM.
enum class F32RhsContiguity {
    kUnsupported,
    kKContig,
    kNContig
};

/// @brief Compute strategy for the selected K-contiguous RHS.
///
/// `kRawRows*` read the K-contiguous RHS rows directly; `kPackB*` transpose
/// them into K-major B panels first. A micro-panel covers one 16-column (Nr)
/// block; a macro panel covers a whole Nc block of micro-panels.
enum class F32KContigStrategy {
    /// Raw rows, one pass over the whole N extent: 3/2/1-row tiles over
    /// 4-column blocks plus 2/1-column remainder tiles. No K panels.
    kRawRowsFullN,
    /// Raw rows in outer 16-column N blocks, same 3/2/1-row x 4-column tiles
    /// inside each block. No K panels.
    kRawRowsBlockedN,
    /// Three-layer core: 16-column N blocks -> 512-deep K panels packed into
    /// one micro-panel -> 6/4/3/2/1-row x 16-column tiles.
    kPackBMicroPanel,
    /// Five-layer core for large M: 64-column N blocks -> 512-deep K panels
    /// packed into a macro panel -> 96-row M blocks -> 16-column micro-panels
    /// -> 6/4/3/2/1-row tiles.
    kPackBMacroPanel
};

/// @brief Pure K-contiguous strategy decision and its covered N extent.
///
/// The selected strategy core covers all M rows; `n_full` is the N extent
/// covered by that core, with the caller owning the remaining N tail.
struct F32KContigPlan {
    F32KContigStrategy strategy;
    int64_t n_full;
};

/// @brief Selects the ordered K-contiguous strategy for pre-validated args.
constexpr F32KContigPlan PlanF32KContigAvx2(const GemmArgs& args) noexcept {
    // RawRowsBlockedN: 3 <= M <= 9, K >= 128, N > 16; raw rows in 16-column N
    // blocks. Takes precedence at the M=9, N>16 boundary.
    if (args.m >= kF32Avx2RawRowsBlockedNMinM && args.m <= kF32Avx2RawRowsBlockedNMaxM &&
        args.k >= kF32Avx2RawRowsBlockedNMinK && args.n > kF32Avx2NBlock) {
        return {.strategy = F32KContigStrategy::kRawRowsBlockedN, .n_full = args.n};
    }

    // Packed B: M >= 10 with N >= 16, plus M == 9 with N >= 16 when the raw-row
    // blocked path did not take it (K < 128 or N == 16). Large M uses the
    // macro-panel five-layer core; smaller M keeps the micro-panel core.
    if (args.m > kF32Avx2RawRowsFullNMaxM && args.n >= kF32Avx2NBlock) {
        const auto strategy = args.m >= kF32Avx2PackBMacroPanelMinM
                                      ? F32KContigStrategy::kPackBMacroPanel
                                      : F32KContigStrategy::kPackBMicroPanel;
        return {.strategy = strategy, .n_full = args.n - args.n % kF32Avx2NBlock};
    }

    // RawRowsFullN: N < 16 for any M, or M <= 8 outside the blocked raw-row shape.
    return {.strategy = F32KContigStrategy::kRawRowsFullN, .n_full = args.n};
}

/// @brief Whether the K-contiguous N tail should run in bounded K panels.
///
/// K-contiguous tail rows otherwise re-scan `tail_cols * k` floats for every
/// row block; paneling keeps the tail B slice cache-resident across row blocks.
constexpr bool ShouldPanelizeF32KContigTail(int64_t tail_cols, int64_t k) noexcept {
    return tail_cols > 0 && tail_cols < kF32Avx2NBlock &&
           k > kF32Avx2KContigTailPanelBudgetBytes /
                           (tail_cols * static_cast<int64_t>(sizeof(float)));
}

/// @brief Compute strategy for the selected N-contiguous RHS.
enum class F32NContigStrategy {
    /// Tiny M: exact 1/2/3-row tiles over 32-column N blocks with KC=64
    /// K panels. The remainder path covers a 16-column block when at least
    /// 16 columns remain plus 8-column full/masked tail tiles; when `n_full`
    /// is zero it covers all columns.
    kTinyM,
    /// 16-column 6/4/2/1-row register-blocked core with Nc/Kc/Mc/Nr/Mr
    /// blocking and optional local B packing for large strided shapes; the
    /// caller owns the remaining N tail.
    kBlockedPanel,
    /// Fewer than 16 columns: tail tiles only. When at least 8 columns exist,
    /// the first 8-column block uses unmasked vector loads/stores and the
    /// remaining columns use masked loads/stores; shorter tails are all masked.
    kMaskedTailOnly
};

/// @brief Pure N-contiguous strategy decision and its full-width core extent.
///
/// `n_full` is a multiple of the selected strategy's N block width. The caller
/// owns the remaining columns below that alignment: the tiny-M strategy leaves
/// fewer than 32 columns (or all columns when `n_full == 0`) for 16-column
/// blocks and tail tiles; the blocked strategy leaves fewer than 16 columns for
/// tail tiles; and the tail-only strategy sets `n_full` to zero so tail tiles
/// cover all columns.
struct F32NContigPlan {
    F32NContigStrategy strategy;
    int64_t n_full;
};

/// @brief Whether large strided N-contiguous shapes benefit from local B packing.
constexpr bool ShouldPackB(const GemmArgs& args) noexcept {
    constexpr int64_t kPackBMinM = 8;
    constexpr int64_t kPackBMinK = 2048;
    constexpr int64_t kPackBMinN = 3072;
    constexpr int64_t kPackBStrideMultiple = 1024 / sizeof(float);
    return args.m >= kPackBMinM && args.k >= kPackBMinK &&
           args.n >= kPackBMinN && args.b_k_stride >= args.n &&
           args.b_k_stride % kPackBStrideMultiple == 0;
}

/// @brief Selects the ordered N-contiguous strategy for pre-validated args.
constexpr F32NContigPlan PlanF32NContigAvx2(const GemmArgs& args) noexcept {
    if (args.n < kF32Avx2NBlock) {
        return {.strategy = F32NContigStrategy::kMaskedTailOnly, .n_full = 0};
    }

    if (args.m <= kF32Avx2TinyMaxM) {
        return {.strategy = F32NContigStrategy::kTinyM,
                .n_full = args.n - args.n % kF32Avx2TinyMNBlock};
    }

    return {.strategy = F32NContigStrategy::kBlockedPanel,
            .n_full = args.n - args.n % kF32Avx2NBlock};
}

/// @brief Whether the N-contiguous AVX2 driver amortizes its setup.
///
/// Single-row shapes need two 32-column tiny-M blocks. Most multi-row shapes
/// need an 8-column block; tall matrices amortize a masked tile as well.
constexpr bool CanUseF32NContigAvx2(int64_t m, int64_t k, int64_t n) noexcept {
    if (k < kF32Avx2NContigMinK) {
        return false;
    }

    if (m == 1) {
        return n >= kF32Avx2NContigSingleRowMinN;
    }

    // The scalar driver has a dedicated four-column tile that wins near the
    // narrow AVX2 cutoff when K is short and the row count is still modest.
    constexpr int64_t kNarrowTailMinM = 128;
    constexpr int64_t kFourColumnTailMinM = 512;
    constexpr int64_t kFourColumnTailMinK = 32;
    const bool prefer_scalar_four_columns = n == 4 && m < kFourColumnTailMinM && k < kFourColumnTailMinK;
    return n >= kF32Avx2NContigMultiRowMinN ||
           (m >= kNarrowTailMinM && n > 0 && !prefer_scalar_four_columns);
}

/// @brief Selects the RHS contiguity an AVX2 GEMM can use for pre-validated args.
///
/// Empty extents and non-unit lhs K / output N strides are rejected first, and
/// K-contiguous RHS wins over N-contiguous RHS. The N-contiguous driver's
/// amortization threshold and plan own tiny-M, narrow-N and K-panel strategy
/// selection. Callers own the scalar or reference fallback for `kUnsupported`.
constexpr F32RhsContiguity SelectF32RhsContiguityAvx2(const GemmArgs& args) noexcept {
    if (args.m <= 0 || args.n <= 0 || args.k <= 0 ||
        args.a_k_stride != 1 || args.c_n_stride != 1) {
        return F32RhsContiguity::kUnsupported;
    }

    if (args.b_k_stride == 1) {
        return F32RhsContiguity::kKContig;
    }

    if (args.b_n_stride == 1 && CanUseF32NContigAvx2(args.m, args.k, args.n)) {
        return F32RhsContiguity::kNContig;
    }
    return F32RhsContiguity::kUnsupported;
}

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
/// @brief Chooses an FP32 GEMM entry after the caller has established AVX2/FMA eligibility.
constexpr GemmKernel SelectGemmA32B32Avx2(const GemmArgs& args) noexcept {
    switch (SelectF32RhsContiguityAvx2(args)) {
        case F32RhsContiguity::kKContig:
            return &RunGemmA32B32RhsKContigAvx2;
        case F32RhsContiguity::kNContig:
            return &RunGemmA32B32RhsNContigAvx2;
        case F32RhsContiguity::kUnsupported:
            break;
    }
    return &RunGemmA32B32Scalar;
}
#endif

enum class PackedBStrategy {
    kScan,
    kBlocked,
    kReference
};

/// @brief Selects a consumer for a validated packed-B slice with nonempty output.
constexpr PackedBStrategy PlanPackedB(const PackedGemmF32Args& packed) noexcept {
    const auto& args = packed.gemm;
    if (args.k == 0 || args.c_n_stride != 1) {
        return PackedBStrategy::kReference;
    }

    constexpr int64_t kBlockedMinM = 9;
    constexpr int64_t nr = kCpuBPanelF32Kc512Nr16NR;
    if (args.m >= kBlockedMinM && args.n >= nr && args.a_k_stride == 1 &&
        packed.weight_n_offset % nr == 0) {
        return PackedBStrategy::kBlocked;
    }
    return PackedBStrategy::kScan;
}

} // namespace aethermind::cpu::detail

#endif
