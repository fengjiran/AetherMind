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

// Shared panel width, checked against kGemmAvx2NR in the AVX2 driver.
inline constexpr int64_t kF32Avx2PanelNBlock = 16;

// K-contiguous unpacked strategy thresholds.
inline constexpr int64_t kF32Avx2UnpackedFullNMaxM = 8;
inline constexpr int64_t kF32Avx2UnpackedNBlock16MinM = 3;
inline constexpr int64_t kF32Avx2UnpackedNBlock16MaxM = 9;
inline constexpr int64_t kF32Avx2UnpackedNBlock16MinK = 128;

// N-contiguous small-M tile width and exact-row limit.
inline constexpr int64_t kF32Avx2SmallMNBlock = 32;
inline constexpr int64_t kF32Avx2SmallMMaxM = 3;

// N-contiguous driver entry thresholds.
inline constexpr int64_t kF32Avx2NContiguousMinK = 8;
inline constexpr int64_t kF32Avx2NContiguousMultiRowMinN = 8;
inline constexpr int64_t kF32Avx2NContiguousSingleRowMinN = 64;

/// @brief Contiguous RHS dimension selected for an F32 AVX2 GEMM.
enum class F32RhsContiguity {
    kUnsupported,
    kKContiguous,
    kNContiguous
};

/// @brief Compute strategy for the selected K-contiguous RHS, named as
///        <micro-kernel><outer blocking>.
enum class F32KContiguousStrategy {
    /// Unpacked 3x4 micro-kernel with 2/1-row remainder kernels over full N;
    /// each RHS row is walked once per tile.
    kUnpackedFullN,
    /// The same unpacked 3x4 micro-kernel with N split into 16-column blocks,
    /// so one strided RHS row set stays cache resident.
    kUnpackedNBlock16,
    /// Runtime-packed B panels consumed by the 6x16 register tile; K, N and
    /// the blocked M rows are all tiled.
    kPackedPanel
};

/// @brief Pure K-contiguous strategy decision and its covered N extent.
///
/// The selected driver covers all M rows; `n_full` is the N extent covered by
/// the packed-panel core, with the caller owning the remaining N tail.
struct F32KContiguousPlan {
    F32KContiguousStrategy strategy;
    int64_t n_full;
};

/// @brief Selects the ordered K-contiguous strategy for pre-validated args.
constexpr F32KContiguousPlan PlanF32KContiguousAvx2(const GemmArgs& args) noexcept {
    // N-blocked unpacked is the more specific strategy and must be checked
    // before the full-N unpacked fallback.
    if (args.m >= kF32Avx2UnpackedNBlock16MinM && args.m <= kF32Avx2UnpackedNBlock16MaxM &&
        args.k >= kF32Avx2UnpackedNBlock16MinK && args.n > kF32Avx2PanelNBlock) {
        return {.strategy = F32KContiguousStrategy::kUnpackedNBlock16,
                .n_full = args.n};
    }

    if (args.n < kF32Avx2PanelNBlock || args.m <= kF32Avx2UnpackedFullNMaxM) {
        return {.strategy = F32KContiguousStrategy::kUnpackedFullN,
                .n_full = args.n};
    }

    // The blocked driver folds an odd final M row through its 1x16 core in the
    // same B-panel pass, avoiding a second raw-RHS traversal for the tail row.
    return {.strategy = F32KContiguousStrategy::kPackedPanel,
            .n_full = args.n - args.n % kF32Avx2PanelNBlock};
}

/// @brief Compute strategy for the selected N-contiguous RHS.
enum class F32NContiguousStrategy {
    /// Small M: exact 1/2/3-row tiles over 32-column N blocks with bounded K
    /// panels. When `n_full` is zero the remainder path still covers all
    /// columns through 16-column blocks and tail tiles.
    kSmallM,
    /// 16-column 6/4/2/1-row panel core; the caller owns the remaining N tail.
    kBlockedPanel,
    /// Fewer than 16 columns: tail tiles only. A full 8-column block uses
    /// unmasked vector loads/stores and the remaining columns use masks.
    kMaskedTailOnly
};

/// @brief Pure N-contiguous strategy decision and its full-width core extent.
///
/// `n_full` is a multiple of the selected strategy's N block width. The caller
/// owns the remaining columns below that alignment: the small-M strategy leaves
/// fewer than 32 columns (or all columns when `n_full == 0`) for 16-column
/// blocks and tail tiles; the blocked strategy leaves fewer than 16 columns for
/// tail tiles; and the tail-only strategy sets `n_full` to zero so tail tiles
/// cover all columns.
struct F32NContiguousPlan {
    F32NContiguousStrategy strategy;
    int64_t n_full;
};

/// @brief Selects the ordered N-contiguous strategy for pre-validated args.
constexpr F32NContiguousPlan PlanF32NContiguousAvx2(const GemmArgs& args) noexcept {
    if (args.n < kF32Avx2PanelNBlock) {
        return {.strategy = F32NContiguousStrategy::kMaskedTailOnly, .n_full = 0};
    }

    if (args.m <= kF32Avx2SmallMMaxM) {
        return {.strategy = F32NContiguousStrategy::kSmallM,
                .n_full = args.n - args.n % kF32Avx2SmallMNBlock};
    }

    return {.strategy = F32NContiguousStrategy::kBlockedPanel,
            .n_full = args.n - args.n % kF32Avx2PanelNBlock};
}

/// @brief Whether the N-contiguous AVX2 driver amortizes its setup.
///
/// Multi-row shapes need at least one 8-lane column vector; single-row shapes
/// stay on scalar until two 32-column small-M blocks are present, where measured
/// prepared Linear calls start beating the scalar row driver.
constexpr bool CanUseF32NContiguousAvx2(int64_t m, int64_t k, int64_t n) noexcept {
    if (k < kF32Avx2NContiguousMinK) {
        return false;
    }

    if (m == 1) {
        return n >= kF32Avx2NContiguousSingleRowMinN;
    }
    return n >= kF32Avx2NContiguousMultiRowMinN;
}

/// @brief Selects the RHS contiguity an AVX2 GEMM can use for pre-validated args.
///
/// Empty extents and non-unit lhs K / output N strides are rejected first, and
/// K-contiguous RHS wins over N-contiguous RHS. The N-contiguous driver's
/// amortization threshold and plan own small-M, narrow-N and K-panel strategy
/// selection. Callers own the scalar or reference fallback for `kUnsupported`.
constexpr F32RhsContiguity SelectF32Avx2RhsContiguity(const GemmArgs& args) noexcept {
    if (args.m <= 0 || args.n <= 0 || args.k <= 0 ||
        args.a_k_stride != 1 || args.c_n_stride != 1) {
        return F32RhsContiguity::kUnsupported;
    }

    if (args.b_k_stride == 1) {
        return F32RhsContiguity::kKContiguous;
    }

    if (args.b_n_stride == 1 && CanUseF32NContiguousAvx2(args.m, args.k, args.n)) {
        return F32RhsContiguity::kNContiguous;
    }
    return F32RhsContiguity::kUnsupported;
}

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
