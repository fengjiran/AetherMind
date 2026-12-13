/// @file gemm_a32_w32_avx2.cpp
/// @brief F32 (A32W32) AVX2 GEMM entry, blocking drivers and tile primitives.
///
/// Layer map (dependencies point downward only):
///   L4 entry/orchestration: RunGemmA32W32Avx2; owns the dispatch plan,
///      tail coverage and scalar delegation.
///   L3 drivers: panel/rectangle loops over pre-described extents; never call
///      scalar or reference fallbacks.
///   L2 primitives: single-tile intrinsics; no Status, allocation or fallback.
///   L1 policy: F32Avx2Plan / SelectF32Avx2RhsContiguity in gemm_a32_w32_policy.h.
///   L0 contract: GemmArgs in gemm_internal.h.
/// The DupA measurement candidate lives in
/// tests/benchmark/cpu_kernels/gemm_avx2_candidates.cpp.

#include "aethermind/backend/cpu/kernels/common/simd_utils.h"
#include "aethermind/base/macros.h"
#include "backend/cpu/kernels/dot_product/dot_product_internal.h"
#include "gemm_a32_w32_policy.h"
#include "gemm_avx2_internal.h"
#include "gemm_internal.h"

#include <algorithm>
#include <cstddef>
#include <immintrin.h>

namespace aethermind::cpu::detail {
namespace {

constexpr int64_t kAvx2RowsPerPair = 2;
constexpr int64_t kAvx2ColBlock = 4;

static_assert(kF32Avx2NR == kGemmAvx2NR);

// NOLINTBEGIN(portability-simd-intrinsics)

// ---- L2 primitives --------------------------------------------------------
// Single-tile intrinsics; callers pass validated typed pointers and strides.

// One K step keeps twelve sums, two B vectors, and one A broadcast live.
// Keeping this loop separate from the panel driver lets the sums stay in YMM
// registers across the full panel. The first K panel overwrites the output;
// later panels add their partial sums.
AM_NOINLINE void AccumulateDirectF32Tile6x16Avx2(
        const float* lhs, const float* panel, int64_t depth, int64_t output_stride,
        float* output, int64_t lhs_stride, bool accumulate) noexcept {
    struct RowSum {
        __m256 lo = _mm256_setzero_ps();
        __m256 hi = _mm256_setzero_ps();
    };

    RowSum acc[kGemmAvx2MR6];
    const float* rows[kGemmAvx2MR6];
    for (int row = 0; row < kGemmAvx2MR6; ++row) {
        rows[row] = lhs + row * lhs_stride;
    }

    for (int64_t k = 0; k < depth; ++k) {
        const __m256 lo = _mm256_load_ps(panel + k * kGemmAvx2NR);
        const __m256 hi = _mm256_load_ps(panel + k * kGemmAvx2NR + 8);
        for (int row = 0; row < kGemmAvx2MR6; ++row) {
            const __m256 a = _mm256_broadcast_ss(rows[row] + k);
            acc[row].lo = _mm256_fmadd_ps(a, lo, acc[row].lo);
            acc[row].hi = _mm256_fmadd_ps(a, hi, acc[row].hi);
        }
    }

    for (int row = 0; row < kGemmAvx2MR6; ++row) {
        float* out = output + row * output_stride;
        __m256 lo = acc[row].lo;
        __m256 hi = acc[row].hi;
        if (accumulate) {
            lo = _mm256_add_ps(_mm256_loadu_ps(out), lo);
            hi = _mm256_add_ps(_mm256_loadu_ps(out + 8), hi);
        }
        _mm256_storeu_ps(out, lo);
        _mm256_storeu_ps(out + 8, hi);
    }
}

// Computes one K-contiguous GEMM output row. Each group shares the LHS
// vector loads across four outputs with two accumulator chains per output.
void ComputeF32RowAvx2(const float* lhs, const float* rhs, std::size_t k,
                       std::size_t n, std::size_t rhs_n_stride, float* out) noexcept {
    std::size_t col = 0;
    for (; col + kAvx2ColBlock <= n; col += kAvx2ColBlock) {
        const float* r0 = rhs + col * rhs_n_stride;
        const float* r1 = r0 + rhs_n_stride;
        const float* r2 = r1 + rhs_n_stride;
        const float* r3 = r2 + rhs_n_stride;

        __m256 sum00 = _mm256_setzero_ps();
        __m256 sum01 = _mm256_setzero_ps();
        __m256 sum10 = _mm256_setzero_ps();
        __m256 sum11 = _mm256_setzero_ps();
        __m256 sum20 = _mm256_setzero_ps();
        __m256 sum21 = _mm256_setzero_ps();
        __m256 sum30 = _mm256_setzero_ps();
        __m256 sum31 = _mm256_setzero_ps();

        std::size_t inner = 0;
        for (; inner + 16 <= k; inner += 16) {
            const __m256 lhs0 = _mm256_loadu_ps(lhs + inner);
            const __m256 lhs1 = _mm256_loadu_ps(lhs + inner + 8);
            sum00 = _mm256_fmadd_ps(lhs0, _mm256_loadu_ps(r0 + inner), sum00);
            sum01 = _mm256_fmadd_ps(lhs1, _mm256_loadu_ps(r0 + inner + 8), sum01);
            sum10 = _mm256_fmadd_ps(lhs0, _mm256_loadu_ps(r1 + inner), sum10);
            sum11 = _mm256_fmadd_ps(lhs1, _mm256_loadu_ps(r1 + inner + 8), sum11);
            sum20 = _mm256_fmadd_ps(lhs0, _mm256_loadu_ps(r2 + inner), sum20);
            sum21 = _mm256_fmadd_ps(lhs1, _mm256_loadu_ps(r2 + inner + 8), sum21);
            sum30 = _mm256_fmadd_ps(lhs0, _mm256_loadu_ps(r3 + inner), sum30);
            sum31 = _mm256_fmadd_ps(lhs1, _mm256_loadu_ps(r3 + inner + 8), sum31);
        }

        if (inner + 8 <= k) {
            const __m256 lhs0 = _mm256_loadu_ps(lhs + inner);
            sum00 = _mm256_fmadd_ps(lhs0, _mm256_loadu_ps(r0 + inner), sum00);
            sum10 = _mm256_fmadd_ps(lhs0, _mm256_loadu_ps(r1 + inner), sum10);
            sum20 = _mm256_fmadd_ps(lhs0, _mm256_loadu_ps(r2 + inner), sum20);
            sum30 = _mm256_fmadd_ps(lhs0, _mm256_loadu_ps(r3 + inner), sum30);
            inner += 8;
        }

        float o0 = HorizontalSumAvx2(_mm256_add_ps(sum00, sum01));
        float o1 = HorizontalSumAvx2(_mm256_add_ps(sum10, sum11));
        float o2 = HorizontalSumAvx2(_mm256_add_ps(sum20, sum21));
        float o3 = HorizontalSumAvx2(_mm256_add_ps(sum30, sum31));

        for (; inner < k; ++inner) {
            const float input = lhs[inner];
            o0 += input * r0[inner];
            o1 += input * r1[inner];
            o2 += input * r2[inner];
            o3 += input * r3[inner];
        }

        out[col] = o0;
        out[col + 1] = o1;
        out[col + 2] = o2;
        out[col + 3] = o3;
    }

    for (; col < n; ++col) {
        out[col] = DotProductF32Avx2(lhs, rhs + col * rhs_n_stride, k);
    }
}

// Computes a 2-row x N K-contiguous GEMM tile and overwrites the output.
// Two rows share each of four weight vectors across eight independent sums.
void ComputeF32RowPairAvx2(const float* lhs0, const float* lhs1, const float* rhs,
                           int64_t k, int64_t n, int64_t rhs_n_stride,
                           float* out0, float* out1) noexcept {
    int64_t col = 0;
    for (; col + kAvx2ColBlock <= n; col += kAvx2ColBlock) {
        const float* r0 = rhs + col * rhs_n_stride;
        const float* r1 = r0 + rhs_n_stride;
        const float* r2 = r1 + rhs_n_stride;
        const float* r3 = r2 + rhs_n_stride;

        __m256 s00 = _mm256_setzero_ps();
        __m256 s01 = _mm256_setzero_ps();
        __m256 s02 = _mm256_setzero_ps();
        __m256 s03 = _mm256_setzero_ps();
        __m256 s10 = _mm256_setzero_ps();
        __m256 s11 = _mm256_setzero_ps();
        __m256 s12 = _mm256_setzero_ps();
        __m256 s13 = _mm256_setzero_ps();

        int64_t inner = 0;
        for (; inner + 8 <= k; inner += 8) {
            const __m256 x0 = _mm256_loadu_ps(lhs0 + inner);
            const __m256 x1 = _mm256_loadu_ps(lhs1 + inner);
            s00 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(r0 + inner), s00);
            s01 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(r1 + inner), s01);
            s02 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(r2 + inner), s02);
            s03 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(r3 + inner), s03);
            s10 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(r0 + inner), s10);
            s11 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(r1 + inner), s11);
            s12 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(r2 + inner), s12);
            s13 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(r3 + inner), s13);
        }

        float o00 = HorizontalSumAvx2(s00);
        float o01 = HorizontalSumAvx2(s01);
        float o02 = HorizontalSumAvx2(s02);
        float o03 = HorizontalSumAvx2(s03);
        float o10 = HorizontalSumAvx2(s10);
        float o11 = HorizontalSumAvx2(s11);
        float o12 = HorizontalSumAvx2(s12);
        float o13 = HorizontalSumAvx2(s13);
        for (; inner < k; ++inner) {
            const float x0 = lhs0[inner];
            const float x1 = lhs1[inner];
            o00 += x0 * r0[inner];
            o01 += x0 * r1[inner];
            o02 += x0 * r2[inner];
            o03 += x0 * r3[inner];
            o10 += x1 * r0[inner];
            o11 += x1 * r1[inner];
            o12 += x1 * r2[inner];
            o13 += x1 * r3[inner];
        }

        out0[col] = o00;
        out0[col + 1] = o01;
        out0[col + 2] = o02;
        out0[col + 3] = o03;
        out1[col] = o10;
        out1[col + 1] = o11;
        out1[col + 2] = o12;
        out1[col + 3] = o13;
    }

    for (; col < n; ++col) {
        out0[col] = DotProductF32Avx2(lhs0, rhs + col * rhs_n_stride, k);
        out1[col] = DotProductF32Avx2(lhs1, rhs + col * rhs_n_stride, k);
    }
}

// Rows x 16 N-contiguous tile over one K panel. The first panel overwrites the
// output; later panels accumulate into it.
template<int Rows>
void AccumulateF32NContiguousTileAvx2(const float* lhs, const float* rhs, float* output,
                                      int64_t lhs_m_stride, int64_t rhs_k_stride,
                                      int64_t output_m_stride, int64_t depth,
                                      bool first_panel) noexcept {
    __m256 acc[Rows][2]{};
    if (!first_panel) {
        for (int row = 0; row < Rows; ++row) {
            const float* dst = output + row * output_m_stride;
            acc[row][0] = _mm256_loadu_ps(dst);
            acc[row][1] = _mm256_loadu_ps(dst + 8);
        }
    }

    for (int64_t k = 0; k < depth; ++k) {
        const float* weights = rhs + k * rhs_k_stride;
        const __m256 low = _mm256_loadu_ps(weights);
        const __m256 high = _mm256_loadu_ps(weights + 8);
        for (int row = 0; row < Rows; ++row) {
            const __m256 input = _mm256_broadcast_ss(lhs + row * lhs_m_stride + k);
            acc[row][0] = _mm256_fmadd_ps(input, low, acc[row][0]);
            acc[row][1] = _mm256_fmadd_ps(input, high, acc[row][1]);
        }
    }

    for (int row = 0; row < Rows; ++row) {
        float* dst = output + row * output_m_stride;
        _mm256_storeu_ps(dst, acc[row][0]);
        _mm256_storeu_ps(dst + 8, acc[row][1]);
    }
}

// ---- L3 drivers -----------------------------------------------------------
// Blocking over K/N/M extents. No scalar/reference fallback and no capability
// checks; the entry or an L4 helper owns both.

// The production 6x16 micro-kernel keeps twelve independent accumulator
// chains. The 6/4/2-row decomposition keeps complete row pairs on the same B
// panel. Candidates can add pack variants without changing this driver.
void RunBlockedTile6DriverAvx2(const GemmArgs& args, int64_t m_full, int64_t n_full) noexcept {
    AM_DCHECK(m_full >= 0 && m_full <= args.m);
    AM_DCHECK(n_full >= 0 && n_full <= args.n && n_full % kGemmAvx2NR == 0);
    const auto* const lhs_data = reinterpret_cast<const float*>(args.a);
    auto* const output_data = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride();
    const int64_t rhs_n_stride = args.b_n_stride();
    const int64_t output_m_stride = args.c_m_stride();
    const size_t rhs_row_bytes = static_cast<size_t>(rhs_n_stride) * sizeof(float);
    const int64_t paired_rows = m_full - m_full % 2;

    alignas(32) float buf_b[kGemmAvx2KC * kGemmAvx2NR];

    for (int64_t kb = 0; kb < args.k; kb += kGemmAvx2KC) {
        const int64_t kc_len = std::min(kGemmAvx2KC, args.k - kb);
        const bool accumulate = kb != 0;
        for (int64_t nb = 0; nb < n_full; nb += kGemmAvx2NR) {
            const auto* const b_src = args.b + (nb * rhs_n_stride + kb) * sizeof(float);
            PackGemmBPanelAvx2<F32GemmWeightOps, false>(b_src, rhs_row_bytes, kc_len, buf_b);
            for (int64_t row = 0; row < paired_rows;) {
                const int64_t remaining = paired_rows - row;
                AM_DCHECK(remaining % 2 == 0);
                if (remaining >= kGemmAvx2MR6) {
                    AccumulateDirectF32Tile6x16Avx2(
                            lhs_data + row * lhs_m_stride + kb,
                            buf_b, kc_len, output_m_stride,
                            output_data + row * output_m_stride + nb,
                            lhs_m_stride, accumulate);
                    row += kGemmAvx2MR6;
                } else if (remaining >= 4) {
                    AccumulateF32Tile4x16Avx2(
                            lhs_data + row * lhs_m_stride + kb,
                            buf_b, kc_len, output_m_stride,
                            output_data + row * output_m_stride + nb,
                            lhs_m_stride, accumulate);
                    row += 4;
                } else {
                    AccumulateF32Tile2x16Avx2(
                            lhs_data + row * lhs_m_stride + kb,
                            buf_b, kc_len, output_m_stride,
                            output_data + row * output_m_stride + nb,
                            lhs_m_stride, accumulate);
                    row += 2;
                }
            }

            if (paired_rows < m_full) {
                const float* lhs_row = lhs_data + paired_rows * lhs_m_stride + kb;
                AccumulateF32TileNx16CoreAvx2<1>(
                        buf_b, kc_len, output_m_stride,
                        output_data + paired_rows * output_m_stride + nb,
                        [=](int, int64_t k) {
                            return _mm256_broadcast_ss(lhs_row + k);
                        },
                        accumulate);
            }
        }
    }
}

// Overwrites a nonempty rectangle directly from K-contiguous weight rows.
void RunKContiguousRowPairAvx2(const GemmArgs& args, int64_t row_begin, int64_t row_end,
                               int64_t col_begin, int64_t col_end) noexcept {
    AM_DCHECK(row_begin < row_end);
    AM_DCHECK(col_begin < col_end);
    const int64_t cols = col_end - col_begin;
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const int64_t lhs_m_stride = args.a_m_stride();
    const int64_t rhs_n_stride = args.b_n_stride();
    const int64_t output_m_stride = args.c_m_stride();
    const auto* rhs = reinterpret_cast<const float*>(args.b) + col_begin * rhs_n_stride;
    auto* output = reinterpret_cast<float*>(args.c) + col_begin;
    int64_t row = row_begin;
    while (row + kAvx2RowsPerPair <= row_end) {
        ComputeF32RowPairAvx2(lhs + row * lhs_m_stride,
                              lhs + (row + 1) * lhs_m_stride,
                              rhs, args.k, cols, rhs_n_stride,
                              output + row * output_m_stride,
                              output + (row + 1) * output_m_stride);
        row += kAvx2RowsPerPair;
    }

    if (row < row_end) {
        ComputeF32RowAvx2(
                lhs + row * lhs_m_stride, rhs,
                args.k, cols, rhs_n_stride,
                output + row * output_m_stride);
    }
}

// Covers the 16-aligned N core only; the caller owns the N tail.
void RunNContiguousDriverAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    AM_DCHECK(n_full >= 0 && n_full <= args.n && n_full % kGemmAvx2NR == 0);
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const auto* rhs = reinterpret_cast<const float*>(args.b);
    auto* output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride();
    const int64_t rhs_k_stride = args.b_k_stride();
    const int64_t output_m_stride = args.c_m_stride();
    // Limit the number of strided weight rows touched before advancing N.
    for (int64_t kb = 0; kb < args.k;) {
        constexpr int64_t kKPanel = 128;
        const int64_t depth = std::min(kKPanel, args.k - kb);
        for (int64_t col = 0; col < n_full; col += kGemmAvx2NR) {
            const float* weights = rhs + kb * rhs_k_stride + col;
            int64_t row = 0;
            while (row + 4 <= args.m) {
                AccumulateF32NContiguousTileAvx2<4>(
                        lhs + row * lhs_m_stride + kb, weights,
                        output + row * output_m_stride + col,
                        lhs_m_stride, rhs_k_stride,
                        output_m_stride, depth, kb == 0);
                row += 4;
            }

            if (row + 2 <= args.m) {
                AccumulateF32NContiguousTileAvx2<2>(
                        lhs + row * lhs_m_stride + kb, weights,
                        output + row * output_m_stride + col,
                        lhs_m_stride, rhs_k_stride,
                        output_m_stride, depth, kb == 0);
                row += 2;
            }

            if (row < args.m) {
                AccumulateF32NContiguousTileAvx2<1>(
                        lhs + row * lhs_m_stride + kb, weights,
                        output + row * output_m_stride + col,
                        lhs_m_stride, rhs_k_stride,
                        output_m_stride, depth, kb == 0);
            }
        }
        kb += depth;
    }
}

// ---- L4 orchestration -----------------------------------------------------

// Runs the blocked core over the aligned m_full x n_full rectangle, then
// overwrites the N and M tails with the row-pair driver. The core must write
// every element of the rectangle itself: its first K panel overwrites the
// output and later panels accumulate into it. Keep it out of line to limit
// code size in the dispatcher.
AM_NOINLINE void RunBlockedWithRowPairTailsAvx2(const GemmArgs& args, int64_t m_full,
                                                int64_t n_full) noexcept {
    AM_DCHECK(m_full >= 0 && m_full <= args.m);
    AM_DCHECK(n_full >= 0 && n_full <= args.n);

    RunBlockedTile6DriverAvx2(args, m_full, n_full);
    if (n_full < args.n) {
        RunKContiguousRowPairAvx2(
                args, 0, m_full, n_full, args.n);
    }

    if (m_full < args.m) {
        RunKContiguousRowPairAvx2(
                args, m_full, args.m, 0, args.n);
    }
}

void RunKContiguousPlanAvx2(const GemmArgs& args, const F32Avx2Plan& plan) noexcept {
    if (plan.strategy == F32Avx2Strategy::kRowPairFullN) {
        RunKContiguousRowPairAvx2(args, 0, args.m, 0, args.n);
        return;
    }

    if (plan.strategy == F32Avx2Strategy::kRowPairNBlocked) {
        int64_t col = 0;
        while (col < args.n) {
            const int64_t col_end = col + std::min(kGemmAvx2NR, args.n - col);
            RunKContiguousRowPairAvx2(args, 0, args.m, col, col_end);
            col = col_end;
        }
        return;
    }

    AM_DCHECK(plan.strategy == F32Avx2Strategy::kPackedPanelTile6x16);
    RunBlockedWithRowPairTailsAvx2(args, plan.m_full, plan.n_full);
}

void RunNContiguousPlanAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    RunNContiguousDriverAvx2(args, n_full);
    if (n_full == args.n) {
        return;
    }

    GemmArgs tail = args;
    tail.n -= n_full;
    tail.b = reinterpret_cast<const std::byte*>(reinterpret_cast<const float*>(args.b) + n_full);
    tail.c = reinterpret_cast<std::byte*>(reinterpret_cast<float*>(args.c) + n_full);
    RunGemmA32W32Scalar(tail);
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
void RunGemmA32W32KContiguousAvx2(const GemmArgs& args) noexcept {
    AM_DCHECK(args.m > 0 && args.n > 0 && args.k > 0);
    AM_DCHECK(args.a_k_stride() == 1 && args.b_k_stride() == 1 && args.c_n_stride() == 1);
    RunKContiguousPlanAvx2(args, PlanF32KContiguousAvx2(args));
}

AM_GEMM_AVX2_KEEP_CALL_BOUNDARY
void RunGemmA32W32NContiguousAvx2(const GemmArgs& args) noexcept {
    AM_DCHECK(args.m > 0 && args.n > 0 && args.k > 0);
    AM_DCHECK(args.a_k_stride() == 1 && args.b_n_stride() == 1 && args.c_n_stride() == 1);
    RunNContiguousPlanAvx2(args, AlignedF32NContiguousColumnsAvx2(args));
}

AM_GEMM_AVX2_KEEP_CALL_BOUNDARY
void RunGemmA32W32Avx2(const GemmArgs& args) noexcept {
    switch (SelectF32Avx2RhsContiguity(args)) {
        case F32RhsContiguity::kKContiguous:
            RunGemmA32W32KContiguousAvx2(args);
            return;
        case F32RhsContiguity::kNContiguous:
            RunGemmA32W32NContiguousAvx2(args);
            return;
        case F32RhsContiguity::kUnsupported:
            break;
    }
    RunGemmA32W32Scalar(args);
}

#undef AM_GEMM_AVX2_KEEP_CALL_BOUNDARY
#endif

} // namespace aethermind::cpu::detail
