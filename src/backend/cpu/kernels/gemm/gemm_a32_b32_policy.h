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

/// AVX2 F32 N block / B-panel width; must match kGemmAvx2NR in
/// gemm_avx2_internal.h.
inline constexpr int64_t kF32Avx2NBlock = 16;
/// Upper M bound for full-N unpacked selection.
inline constexpr int64_t kUnpackedFullNMaxM = 8;
/// Bounds for 16-column N-blocked unpacked selection.
inline constexpr int64_t kUnpackedNBlockedMinM = 3;
inline constexpr int64_t kUnpackedNBlockedMaxM = 9;
inline constexpr int64_t kUnpackedNBlockedMinK = 128;
/// Minimum K/N for folding the odd M row into the packed 6x16 blocked path.
inline constexpr int64_t kOddRowFoldMinK = 2048;
inline constexpr int64_t kOddRowFoldMinN = 1024;

/// @brief Contiguous RHS dimension selected for an F32 AVX2 GEMM.
enum class F32RhsContiguity {
    kUnsupported,
    kKContiguous,
    kNContiguous
};

/// @brief Compute strategy for the selected RHS contiguity, named as
///        <micro-kernel><outer blocking>.
enum class F32Avx2Strategy {
    /// No inner strategy: a default-constructed (unsupported) plan, or the
    /// N-contiguous RHS whose single driver needs no further dispatch.
    kNone,
    /// Unpacked 3x4 micro-kernel with 2/1-row remainder kernels.
    kUnpacked,
    /// Runtime-packed B panels consumed by the 6x16 register tile; K, N and
    /// the blocked M rows are all tiled.
    kPackedPanelTile6x16
};

/// @brief N blocking mode for an unpacked plan.
enum class F32UnpackedNBlocking {
    kFullN,
    kBlock16
};

/// @brief Pure K-contiguous strategy decision and its covered rectangle.
///
/// `m_full`/`n_full` describe the rectangle covered by the selected driver;
/// the caller owns the remaining N and M tails. `n_blocking` applies to
/// unpacked plans; the packed plan always carries the default `kFullN`.
struct F32Avx2Plan {
    F32Avx2Strategy strategy = F32Avx2Strategy::kNone;
    int64_t m_full = 0;
    int64_t n_full = 0;
    F32UnpackedNBlocking n_blocking = F32UnpackedNBlocking::kFullN;
};

/// @brief Selects the ordered K-contiguous strategy for pre-validated args.
constexpr F32Avx2Plan PlanF32KContiguousAvx2(const GemmArgs& args) noexcept {
    // N-blocked unpacked is the more specific strategy and must be checked
    // before the full-N unpacked fallback.
    if (args.m >= kUnpackedNBlockedMinM && args.m <= kUnpackedNBlockedMaxM &&
        args.k >= kUnpackedNBlockedMinK && args.n > kF32Avx2NBlock) {
        return {F32Avx2Strategy::kUnpacked, args.m, args.n, F32UnpackedNBlocking::kBlock16};
    }

    if (args.n < kF32Avx2NBlock || args.m <= kUnpackedFullNMaxM) {
        return {F32Avx2Strategy::kUnpacked, args.m, args.n, F32UnpackedNBlocking::kFullN};
    }

    // Wide projections amortize folding the final M row into the B-panel loop;
    // shorter shapes keep it on the unpacked tail, where rereading the RHS costs less.
    const bool fold_odd_row = args.m % 2 != 0 &&
                              args.k >= kOddRowFoldMinK &&
                              args.n >= kOddRowFoldMinN;
    return {F32Avx2Strategy::kPackedPanelTile6x16,
            fold_odd_row ? args.m : args.m - args.m % 2,
            args.n - args.n % kF32Avx2NBlock,
            F32UnpackedNBlocking::kFullN};
}

/// @brief Whether the N-contiguous AVX2 driver amortizes its tile setup.
constexpr bool CanUseF32NContiguousAvx2(int64_t m, int64_t k, int64_t n) noexcept {
    return m >= 4 && k >= 128 && n >= 64;
}

/// @brief Columns the N-contiguous driver covers before the scalar tail.
///
/// The 16-column core alignment is an execution property of that driver; the
/// benefit gate stays in CanUseF32NContiguousAvx2.
constexpr int64_t AlignedF32NContiguousColumnsAvx2(const GemmArgs& args) noexcept {
    return args.n - args.n % kF32Avx2NBlock;
}

/// @brief Selects the RHS contiguity an AVX2 GEMM can use for pre-validated args.
///
/// Empty extents and non-unit lhs K / output N strides are rejected first,
/// K-contiguous RHS wins over N-contiguous RHS, and the N-contiguous driver
/// still has to clear its amortization threshold. Callers own the scalar or
/// reference fallback for `kUnsupported`.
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
