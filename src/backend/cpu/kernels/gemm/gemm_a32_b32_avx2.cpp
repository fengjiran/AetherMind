/// @file gemm_a32_b32_avx2.cpp
/// @brief F32 A32B32 AVX2 GEMM entries, blocking drivers and tile primitives.
///
/// Layer map (dependencies point downward only):
///   L4 entries/orchestration: RunGemmA32B32RhsKContigAvx2 and
///      RunGemmA32B32RhsNContigAvx2 cover the complete output for their RHS
///      layout. Callers choose an entry from validated layout information; the
///      plan helpers select shape strategies and own tail coverage.
///   L3 drivers: panel/rectangle loops over pre-described extents; never call
///      scalar or reference fallbacks.
///   L2 primitives: single-tile intrinsics; no Status, allocation or fallback.
///   L1 policy: SelectF32Avx2RhsContiguity, PlanF32KContigAvx2 and
///      PlanF32NContigAvx2 in gemm_a32_b32_policy.h; plan structs carry the
///      selected strategy and extents.
///   L0 contract: GemmArgs in gemm_internal.h.

#include "aethermind/backend/cpu/kernels/common/simd_utils.h"
#include "aethermind/base/macros.h"
#include "gemm_a32_b32_policy.h"
#include "gemm_avx2_internal.h"
#include "gemm_internal.h"

#include <algorithm>
#include <cstddef>
#include <immintrin.h>

namespace aethermind::cpu::detail {
namespace {

constexpr int64_t kAvx2RowMR = 3;
constexpr int64_t kNContigTinyMKC = 64;

static_assert(kF32Avx2NBlock == kGemmAvx2NR);
static_assert(kF32Avx2TinyMNBlock % 8 == 0);

// NOLINTBEGIN(portability-simd-intrinsics)

// ---- L2 primitives --------------------------------------------------------
// Single-tile intrinsics; callers pass validated typed pointers and strides.

__m256i MakeTailMaskAvx2(int64_t active_lanes) noexcept {
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(active_lanes)), lanes);
}

template<bool Masked>
void RunNContigTailCol8Avx2(const float* lhs,
                            const float* rhs,
                            float* output,
                            int64_t m,
                            int64_t lhs_m_stride,
                            int64_t rhs_k_stride,
                            int64_t output_m_stride,
                            int64_t kc_len,
                            __m256i mask,
                            bool accumulate) noexcept {
    for (int64_t row = 0; row < m;) {
        if (const int64_t remaining = m - row; remaining >= kGemmAvx2MR6) {
            AccumulateF32NContigTileNx8Avx2<kGemmAvx2MR6, 4, Masked>(
                    lhs + row * lhs_m_stride,
                    rhs,
                    output + row * output_m_stride,
                    lhs_m_stride,
                    rhs_k_stride,
                    output_m_stride,
                    kc_len,
                    mask,
                    accumulate);
            row += kGemmAvx2MR6;
        } else if (remaining >= 4) {
            AccumulateF32NContigTileNx8Avx2<4, 4, Masked>(
                    lhs + row * lhs_m_stride,
                    rhs,
                    output + row * output_m_stride,
                    lhs_m_stride,
                    rhs_k_stride,
                    output_m_stride,
                    kc_len,
                    mask,
                    accumulate);
            row += 4;
        } else if (remaining >= 3) {
            AccumulateF32NContigTileNx8Avx2<3, 4, Masked>(
                    lhs + row * lhs_m_stride,
                    rhs,
                    output + row * output_m_stride,
                    lhs_m_stride,
                    rhs_k_stride,
                    output_m_stride,
                    kc_len,
                    mask,
                    accumulate);
            row += 3;
        } else if (remaining >= 2) {
            AccumulateF32NContigTileNx8Avx2<2, 4, Masked>(
                    lhs + row * lhs_m_stride,
                    rhs,
                    output + row * output_m_stride,
                    lhs_m_stride,
                    rhs_k_stride,
                    output_m_stride,
                    kc_len,
                    mask,
                    accumulate);
            row += 2;
        } else {
            AccumulateF32NContigTileNx8Avx2<1, 4, Masked>(
                    lhs + row * lhs_m_stride,
                    rhs,
                    output + row * output_m_stride,
                    lhs_m_stride,
                    rhs_k_stride,
                    output_m_stride,
                    kc_len,
                    mask,
                    accumulate);
            row += 1;
        }
    }
}

// ---- L3 drivers -----------------------------------------------------------
// Blocking over K/N/M extents. No scalar/reference fallback and no capability
// checks; the entry or an L4 helper owns both.

// The production 6x16 micro-kernel keeps twelve independent accumulator
// chains. The 6/4/3/2/1-row decomposition minimizes B-block rereads for M tails.
// N-block outer keeps each 16-column B group streaming and the Mx16 C slice
// cache resident across K blocks. Candidates can add layout variants without
// changing this driver.
void RunKContigSplitNKDriverAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    AM_DCHECK(n_full >= 0 && n_full <= args.n && n_full % kGemmAvx2NR == 0);
    const auto* const lhs = reinterpret_cast<const float*>(args.a);
    auto* const output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_n_stride = args.b_n_stride;
    const int64_t output_m_stride = args.c_m_stride;
    const size_t rhs_row_bytes = static_cast<size_t>(rhs_n_stride) * sizeof(float);

    alignas(32) float buf_b[kGemmAvx2PanelKC * kGemmAvx2NR];

    for (int64_t nb = 0; nb < n_full; nb += kGemmAvx2NR) {
        for (int64_t kb = 0; kb < args.k; kb += kGemmAvx2PanelKC) {
            const int64_t kc_len = std::min(kGemmAvx2PanelKC, args.k - kb);
            const bool accumulate = kb != 0;
            const auto* const b_src = args.b + (nb * rhs_n_stride + kb) * sizeof(float);
            BuildGemmBKMajorAvx2<F32GemmBOperandOps, false>(b_src, rhs_row_bytes, kc_len, buf_b);
            for (int64_t row = 0; row < args.m;) {
                if (const int64_t remaining = args.m - row; remaining >= kGemmAvx2MR6) {
                    AccumulateF32TileNx16Avx2<kGemmAvx2MR6, 1>(
                            lhs + row * lhs_m_stride + kb,
                            buf_b,
                            kc_len,
                            output_m_stride,
                            output + row * output_m_stride + nb,
                            lhs_m_stride,
                            kGemmAvx2NR,
                            accumulate);
                    row += kGemmAvx2MR6;
                } else if (remaining >= 4) {
                    AccumulateF32TileNx16Avx2<4>(
                            lhs + row * lhs_m_stride + kb,
                            buf_b,
                            kc_len,
                            output_m_stride,
                            output + row * output_m_stride + nb,
                            lhs_m_stride,
                            kGemmAvx2NR,
                            accumulate);
                    row += 4;
                } else if (remaining >= 3) {
                    AccumulateF32TileNx16Avx2<3>(
                            lhs + row * lhs_m_stride + kb,
                            buf_b, kc_len, output_m_stride,
                            output + row * output_m_stride + nb,
                            lhs_m_stride, kGemmAvx2NR, accumulate);
                    row += 3;
                } else if (remaining >= 2) {
                    AccumulateF32TileNx16Avx2<2>(
                            lhs + row * lhs_m_stride + kb,
                            buf_b, kc_len, output_m_stride,
                            output + row * output_m_stride + nb,
                            lhs_m_stride, kGemmAvx2NR, accumulate);
                    row += 2;
                } else {
                    AccumulateF32TileNx16Avx2<1>(
                            lhs + row * lhs_m_stride + kb,
                            buf_b, kc_len, output_m_stride,
                            output + row * output_m_stride + nb,
                            lhs_m_stride, kGemmAvx2NR, accumulate);
                    row += 1;
                }
            }
        }
    }
}

// Overwrites a nonempty rectangle directly from K-contiguous rhs rows,
// tiling M by 3 rows with specialized 2/1-row remainder kernels.
void RunKContigDriverAvx2(const GemmArgs& args,
                          int64_t row_begin,
                          int64_t row_end,
                          int64_t col_begin,
                          int64_t col_end) noexcept {
    AM_DCHECK(row_begin < row_end);
    AM_DCHECK(col_begin < col_end);
    const int64_t cols = col_end - col_begin;
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_n_stride = args.b_n_stride;
    const int64_t output_m_stride = args.c_m_stride;
    const auto* rhs = reinterpret_cast<const float*>(args.b) + col_begin * rhs_n_stride;
    auto* output = reinterpret_cast<float*>(args.c) + col_begin;
    int64_t row = row_begin;
    for (; row + kAvx2RowMR <= row_end; row += kAvx2RowMR) {
        ComputeF32KContigBlockAvx2<kAvx2RowMR>(lhs + row * lhs_m_stride,
                                               lhs_m_stride,
                                               rhs,
                                               rhs_n_stride,
                                               args.k,
                                               cols,
                                               output + row * output_m_stride,
                                               output_m_stride);
    }

    if (row + 2 <= row_end) {
        ComputeF32KContigBlockAvx2<2>(lhs + row * lhs_m_stride,
                                      lhs_m_stride,
                                      rhs,
                                      rhs_n_stride,
                                      args.k,
                                      cols,
                                      output + row * output_m_stride,
                                      output_m_stride);
        row += 2;
    }

    if (row < row_end) {
        ComputeF32KContigBlockAvx2<1>(lhs + row * lhs_m_stride,
                                      lhs_m_stride,
                                      rhs,
                                      rhs_n_stride,
                                      args.k,
                                      cols,
                                      output + row * output_m_stride,
                                      output_m_stride);
    }
}

// Store each 16-column block as consecutive 16-float rows in K order.
void PackNContigBPanelAvx2(const float* rhs, int64_t rhs_k_stride,
                           int64_t kc_len, int64_t columns, float* packed) noexcept {
    const int64_t tile_stride = kc_len * kGemmAvx2NR;
    for (int64_t k = 0; k < kc_len; ++k) {
        const float* row = rhs + k * rhs_k_stride;
        for (int64_t col = 0; col < columns; col += kGemmAvx2NR) {
            float* out = packed + col / kGemmAvx2NR * tile_stride + k * kGemmAvx2NR;
            _mm256_store_ps(out, _mm256_loadu_ps(row + col));
            _mm256_store_ps(out + 8, _mm256_loadu_ps(row + col + 8));
        }
    }
}

// Finish all K panels of a C column block before advancing N. Split M on
// multiples of MR so interior macro blocks do not introduce smaller tiles.
template<bool PackB>
AM_NOINLINE void RunNContigDriverAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    static_assert(kGemmAvx2NContigMC % kGemmAvx2MR6 == 0 && kGemmAvx2NContigNC % kGemmAvx2NR == 0);
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const auto* rhs = reinterpret_cast<const float*>(args.b);
    auto* output = reinterpret_cast<float*>(args.c);
    const int64_t rhs_k_stride = PackB ? kGemmAvx2NR : args.b_k_stride;
    alignas(64) float packed_b[PackB ? kGemmAvx2NContigNC * kGemmAvx2NContigKC : 1];

    for (int64_t col_begin = 0; col_begin < n_full;) {
        const int64_t col_end = col_begin + std::min(kGemmAvx2NContigNC, n_full - col_begin);
        for (int64_t kb = 0; kb < args.k;) {
            const int64_t kc_len = std::min(kGemmAvx2NContigKC, args.k - kb);
            const bool accumulate = kb != 0;
            if constexpr (PackB) {
                PackNContigBPanelAvx2(rhs + kb * args.b_k_stride + col_begin,
                                      args.b_k_stride, kc_len, col_end - col_begin, packed_b);
            }
            for (int64_t row_begin = 0; row_begin < args.m;) {
                const int64_t row_end = row_begin + std::min(kGemmAvx2NContigMC, args.m - row_begin);
                for (int64_t col = col_begin; col < col_end; col += kGemmAvx2NR) {
                    const float* rhs_block = PackB ? packed_b + (col - col_begin) * kc_len
                                                   : rhs + kb * args.b_k_stride + col;
                    for (int64_t row = row_begin; row < row_end;) {
                        if (const int64_t remaining = row_end - row; remaining >= kGemmAvx2MR6) {
                            AccumulateF32TileNx16Avx2<kGemmAvx2MR6, 2>(
                                    lhs + row * args.a_m_stride + kb,
                                    rhs_block,
                                    kc_len,
                                    args.c_m_stride,
                                    output + row * args.c_m_stride + col,
                                    args.a_m_stride,
                                    rhs_k_stride,
                                    accumulate);
                            row += kGemmAvx2MR6;
                        } else if (remaining >= 4) {
                            AccumulateF32TileNx16Avx2<4, 2>(
                                    lhs + row * args.a_m_stride + kb,
                                    rhs_block,
                                    kc_len,
                                    args.c_m_stride,
                                    output + row * args.c_m_stride + col,
                                    args.a_m_stride,
                                    rhs_k_stride,
                                    accumulate);
                            row += 4;
                        } else if (remaining >= 2) {
                            AccumulateF32TileNx16Avx2<2>(
                                    lhs + row * args.a_m_stride + kb,
                                    rhs_block,
                                    kc_len,
                                    args.c_m_stride,
                                    output + row * args.c_m_stride + col,
                                    args.a_m_stride,
                                    rhs_k_stride,
                                    accumulate);
                            row += 2;
                        } else {
                            AccumulateF32TileNx16Avx2<1>(
                                    lhs + row * args.a_m_stride + kb,
                                    rhs_block,
                                    kc_len,
                                    args.c_m_stride,
                                    output + row * args.c_m_stride + col,
                                    args.a_m_stride,
                                    rhs_k_stride,
                                    accumulate);
                            row += 1;
                        }
                    }
                }
                row_begin = row_end;
            }
            kb += kc_len;
        }
        col_begin = col_end;
    }
}

AM_NOINLINE void RunNContigTailAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    const int64_t tail_cols = args.n - n_full;
    AM_DCHECK(tail_cols > 0 && tail_cols < kGemmAvx2NR);
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const auto* rhs = reinterpret_cast<const float*>(args.b);
    auto* output = reinterpret_cast<float*>(args.c);
    const int64_t full_cols = tail_cols >= 8 ? 8 : 0;
    const int64_t remaining_cols = tail_cols - full_cols;
    const __m256i remaining_mask = MakeTailMaskAvx2(remaining_cols);

    for (int64_t kb = 0; kb < args.k;) {
        const int64_t kc_len = std::min(kGemmAvx2NContigKC, args.k - kb);
        const bool accumulate = kb != 0;
        const float* tail_rhs = rhs + kb * args.b_k_stride + n_full;
        if (full_cols != 0) {
            RunNContigTailCol8Avx2<false>(lhs + kb,
                                          tail_rhs,
                                          output + n_full,
                                          args.m,
                                          args.a_m_stride,
                                          args.b_k_stride,
                                          args.c_m_stride,
                                          kc_len,
                                          remaining_mask,
                                          accumulate);
        }

        if (remaining_cols > 0) {
            RunNContigTailCol8Avx2<true>(lhs + kb,
                                         tail_rhs + full_cols,
                                         output + n_full + full_cols,
                                         args.m,
                                         args.a_m_stride,
                                         args.b_k_stride,
                                         args.c_m_stride,
                                         kc_len,
                                         remaining_mask,
                                         accumulate);
        }
        kb += kc_len;
    }
}

// ---- L4 orchestration -----------------------------------------------------

// Runs the blocked core over the full M and aligned n_full rectangle, then
// overwrites the N tail with the row driver. The core must write every
// element of the rectangle itself: its first K panel overwrites the output and
// later panels accumulate into it. Keep it out of line to limit code size in
// the dispatcher.
AM_NOINLINE void RunKContigSplitNKWithTailAvx2(const GemmArgs& args,
                                               int64_t n_full) noexcept {
    AM_DCHECK(n_full >= 0 && n_full <= args.n);
    RunKContigSplitNKDriverAvx2(args, n_full);
    if (n_full < args.n) {
        RunKContigDriverAvx2(
                args, 0, args.m, n_full, args.n);
    }
}

// Covers the 32-column aligned N core of the tiny-M strategy; the caller owns
// the remainder.
AM_NOINLINE void RunNContigTinyMDriverAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    AM_DCHECK(args.m >= 1 && args.m <= kF32Avx2TinyMaxM);
    AM_DCHECK(n_full >= 0 && n_full <= args.n && n_full % kF32Avx2TinyMNBlock == 0);
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const auto* rhs = reinterpret_cast<const float*>(args.b);
    auto* output = reinterpret_cast<float*>(args.c);

    for (int64_t kb = 0; kb < args.k;) {
        const int64_t kc_len = std::min(kNContigTinyMKC, args.k - kb);
        const bool accumulate = kb != 0;
        for (int64_t col = 0; col < n_full; col += kF32Avx2TinyMNBlock) {
            const float* const lhs_row = lhs + kb;
            const float* const rhs_block = rhs + kb * args.b_k_stride + col;
            float* const output_block = output + col;
            if (args.m == 1) {
                AccumulateF32TinyMTileNx32Avx2<1, 2>(lhs_row,
                                                     rhs_block,
                                                     output_block,
                                                     args.a_m_stride,
                                                     args.b_k_stride,
                                                     args.c_m_stride,
                                                     kc_len,
                                                     accumulate);
            } else if (args.m == 2) {
                AccumulateF32TinyMTileNx32Avx2<2, 2>(lhs_row,
                                                     rhs_block,
                                                     output_block,
                                                     args.a_m_stride,
                                                     args.b_k_stride,
                                                     args.c_m_stride,
                                                     kc_len,
                                                     accumulate);
            } else {
                AccumulateF32TinyMTileNx32Avx2<3, 2>(lhs_row,
                                                     rhs_block,
                                                     output_block,
                                                     args.a_m_stride,
                                                     args.b_k_stride,
                                                     args.c_m_stride,
                                                     kc_len,
                                                     accumulate);
            }
        }
        kb += kc_len;
    }
}

// Process the 16-column block and tail columns together in each K panel.
template<bool HasTail>
AM_NOINLINE void RunNContigTinyMRemainder16WithTailAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    AM_DCHECK(args.m >= 1 && args.m <= kF32Avx2TinyMaxM);
    const int64_t tail_cols = HasTail ? args.n - n_full - kGemmAvx2NR : 0;
    const int64_t full_cols = tail_cols >= 8 ? 8 : 0;
    const int64_t remaining_cols = tail_cols - full_cols;
    const __m256i remaining_mask = MakeTailMaskAvx2(remaining_cols);
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const auto* rhs = reinterpret_cast<const float*>(args.b);
    auto* const output_block = reinterpret_cast<float*>(args.c) + n_full;

    for (int64_t kb = 0; kb < args.k;) {
        const int64_t kc_len = std::min(kGemmAvx2NContigKC, args.k - kb);
        const bool accumulate = kb != 0;
        const float* const lhs_block = lhs + kb;
        const float* const rhs_block = rhs + kb * args.b_k_stride + n_full;
        if (args.m == 1) {
            AccumulateF32TileNx16Avx2<1>(lhs_block,
                                         rhs_block,
                                         kc_len,
                                         args.c_m_stride,
                                         output_block,
                                         args.a_m_stride,
                                         args.b_k_stride,
                                         accumulate);
        } else if (args.m == 2) {
            AccumulateF32TileNx16Avx2<2>(lhs_block,
                                         rhs_block,
                                         kc_len,
                                         args.c_m_stride,
                                         output_block,
                                         args.a_m_stride,
                                         args.b_k_stride,
                                         accumulate);
        } else {
            AccumulateF32TileNx16Avx2<3>(lhs_block,
                                         rhs_block,
                                         kc_len,
                                         args.c_m_stride,
                                         output_block,
                                         args.a_m_stride,
                                         args.b_k_stride,
                                         accumulate);
        }

        if constexpr (HasTail) {
            if (full_cols != 0) {
                RunNContigTailCol8Avx2<false>(lhs_block,
                                              rhs_block + kGemmAvx2NR,
                                              output_block + kGemmAvx2NR,
                                              args.m,
                                              args.a_m_stride,
                                              args.b_k_stride,
                                              args.c_m_stride,
                                              kc_len,
                                              remaining_mask,
                                              accumulate);
            }

            if (remaining_cols > 0) {
                RunNContigTailCol8Avx2<true>(lhs_block,
                                             rhs_block + kGemmAvx2NR + full_cols,
                                             output_block + kGemmAvx2NR + full_cols,
                                             args.m,
                                             args.a_m_stride,
                                             args.b_k_stride,
                                             args.c_m_stride,
                                             kc_len,
                                             remaining_mask,
                                             accumulate);
            }
        }
        kb += kc_len;
    }
}

AM_NOINLINE void RunNContigTinyMRemainderAvx2(const GemmArgs& args,
                                              int64_t n_full) noexcept {
    const int64_t remainder_cols = args.n - n_full;
    AM_DCHECK(remainder_cols > 0 && remainder_cols < kF32Avx2TinyMNBlock);
    if (remainder_cols < kGemmAvx2NR) {
        RunNContigTailAvx2(args, n_full);
    } else if (remainder_cols == kGemmAvx2NR) {
        RunNContigTinyMRemainder16WithTailAvx2<false>(args, n_full);
    } else {
        RunNContigTinyMRemainder16WithTailAvx2<true>(args, n_full);
    }
}

void RunKContigPlanAvx2(const GemmArgs& args, const F32KContigPlan& plan) noexcept {
    switch (plan.strategy) {
        case F32KContigStrategy::kFullN:
            RunKContigDriverAvx2(args, 0, args.m, 0, args.n);
            return;
        case F32KContigStrategy::kSplitN: {
            int64_t col_begin = 0;
            while (col_begin < args.n) {
                const int64_t col_len = std::min(kF32Avx2NBlock, args.n - col_begin);
                RunKContigDriverAvx2(args, 0, args.m,
                                     col_begin, col_begin + col_len);
                col_begin += col_len;
            }
            return;
        }
        case F32KContigStrategy::kSplitNK:
            RunKContigSplitNKWithTailAvx2(args, plan.n_full);
            return;
    }
}

void RunNContigPlanAvx2(const GemmArgs& args, const F32NContigPlan& plan) noexcept {
    switch (plan.strategy) {
        case F32NContigStrategy::kTinyM:
            if (plan.n_full > 0) {
                RunNContigTinyMDriverAvx2(args, plan.n_full);
            }

            if (plan.n_full < args.n) {
                RunNContigTinyMRemainderAvx2(args, plan.n_full);
            }
            return;
        case F32NContigStrategy::kBlockedPanel:
            if (ShouldPackB(args)) {
                RunNContigDriverAvx2<true>(args, plan.n_full);
            } else {
                RunNContigDriverAvx2<false>(args, plan.n_full);
            }

            if (plan.n_full < args.n) {
                RunNContigTailAvx2(args, plan.n_full);
            }
            return;
        case F32NContigStrategy::kMaskedTailOnly:
            AM_DCHECK(plan.n_full == 0);
            RunNContigTailAvx2(args, 0);
            return;
    }
}

// NOLINTEND(portability-simd-intrinsics)

} // namespace

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
#if defined(__GNUC__) && !defined(__clang__)
// GCC's sibling call to the blocked driver regressed prepared Linear prefill.
#define AM_GEMM_AVX2_KEEP_CALL_BOUNDARY [[gnu::optimize("no-optimize-sibling-calls")]]
#else
#define AM_GEMM_AVX2_KEEP_CALL_BOUNDARY
#endif

AM_GEMM_AVX2_KEEP_CALL_BOUNDARY
void RunGemmA32B32RhsKContigAvx2(const GemmArgs& args) noexcept {
    AM_DCHECK(args.m > 0 && args.n > 0 && args.k > 0);
    AM_DCHECK(args.a_k_stride == 1 && args.b_k_stride == 1 && args.c_n_stride == 1);
    RunKContigPlanAvx2(args, PlanF32KContigAvx2(args));
}

AM_GEMM_AVX2_KEEP_CALL_BOUNDARY
void RunGemmA32B32RhsNContigAvx2(const GemmArgs& args) noexcept {
    AM_DCHECK(args.m > 0 && args.n > 0 && args.k > 0);
    AM_DCHECK(args.a_k_stride == 1 && args.b_n_stride == 1 && args.c_n_stride == 1);
    RunNContigPlanAvx2(args, PlanF32NContigAvx2(args));
}

#undef AM_GEMM_AVX2_KEEP_CALL_BOUNDARY
#endif

} // namespace aethermind::cpu::detail
