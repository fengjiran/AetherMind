/// @file gemm_a32_b32_avx2.cpp
/// @brief F32 A32B32 AVX2 GEMM entries, blocking drivers and tile primitives.
///
/// Layer map (dependencies point downward only):
///   L4 entries/orchestration: RunGemmA32B32RhsKContiguousAvx2 and
///      RunGemmA32B32RhsNContiguousAvx2 cover the complete output for their RHS
///      layout. Callers choose an entry from validated layout information; the
///      plan helpers select shape strategies and own tail coverage.
///   L3 drivers: panel/rectangle loops over pre-described extents; never call
///      scalar or reference fallbacks.
///   L2 primitives: single-tile intrinsics; no Status, allocation or fallback.
///   L1 policy: SelectF32Avx2RhsContiguity, PlanF32KContiguousAvx2 and
///      AlignedF32NContiguousColumnsAvx2 in gemm_a32_b32_policy.h; F32Avx2Plan
///      carries the selected K-contiguous strategy and extents.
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

constexpr int64_t kAvx2UnpackedMR = 3;
constexpr int64_t kAvx2ColBlock = 4;

static_assert(kF32Avx2NBlock == kGemmAvx2NR);

// NOLINTBEGIN(portability-simd-intrinsics)

// ---- L2 primitives --------------------------------------------------------
// Single-tile intrinsics; callers pass validated typed pointers and strides.

// One K step keeps twelve sums, two B vectors, and one A broadcast live.
// Keeping this loop separate from the panel driver lets the sums stay in YMM
// registers across the full panel; the sums are explicitly named scalars
// because an array made GCC store them to the stack on every K step. The first
// K panel overwrites the output; later panels add their partial sums.
AM_NOINLINE void AccumulateF32Tile6x16Avx2(const float* lhs,
                                           const float* panel,
                                           int64_t kc_len,
                                           int64_t output_m_stride,
                                           float* output,
                                           int64_t lhs_m_stride,
                                           bool accumulate) noexcept {
    const float* const r0 = lhs;
    const float* const r1 = r0 + lhs_m_stride;
    const float* const r2 = r1 + lhs_m_stride;
    const float* const r3 = r2 + lhs_m_stride;
    const float* const r4 = r3 + lhs_m_stride;
    const float* const r5 = r4 + lhs_m_stride;

    __m256 s00 = _mm256_setzero_ps();
    __m256 s01 = _mm256_setzero_ps();
    __m256 s10 = _mm256_setzero_ps();
    __m256 s11 = _mm256_setzero_ps();
    __m256 s20 = _mm256_setzero_ps();
    __m256 s21 = _mm256_setzero_ps();
    __m256 s30 = _mm256_setzero_ps();
    __m256 s31 = _mm256_setzero_ps();
    __m256 s40 = _mm256_setzero_ps();
    __m256 s41 = _mm256_setzero_ps();
    __m256 s50 = _mm256_setzero_ps();
    __m256 s51 = _mm256_setzero_ps();

    for (int64_t k = 0; k < kc_len; ++k) {
        const __m256 b0 = _mm256_load_ps(panel + k * kGemmAvx2NR);
        const __m256 b1 = _mm256_load_ps(panel + k * kGemmAvx2NR + 8);
        const __m256 a0 = _mm256_broadcast_ss(r0 + k);
        s00 = _mm256_fmadd_ps(a0, b0, s00);
        s01 = _mm256_fmadd_ps(a0, b1, s01);
        const __m256 a1 = _mm256_broadcast_ss(r1 + k);
        s10 = _mm256_fmadd_ps(a1, b0, s10);
        s11 = _mm256_fmadd_ps(a1, b1, s11);
        const __m256 a2 = _mm256_broadcast_ss(r2 + k);
        s20 = _mm256_fmadd_ps(a2, b0, s20);
        s21 = _mm256_fmadd_ps(a2, b1, s21);
        const __m256 a3 = _mm256_broadcast_ss(r3 + k);
        s30 = _mm256_fmadd_ps(a3, b0, s30);
        s31 = _mm256_fmadd_ps(a3, b1, s31);
        const __m256 a4 = _mm256_broadcast_ss(r4 + k);
        s40 = _mm256_fmadd_ps(a4, b0, s40);
        s41 = _mm256_fmadd_ps(a4, b1, s41);
        const __m256 a5 = _mm256_broadcast_ss(r5 + k);
        s50 = _mm256_fmadd_ps(a5, b0, s50);
        s51 = _mm256_fmadd_ps(a5, b1, s51);
    }

    float* out = output;
    auto store_row = [&](__m256 lo, __m256 hi) noexcept {
        if (accumulate) {
            lo = _mm256_add_ps(_mm256_loadu_ps(out), lo);
            hi = _mm256_add_ps(_mm256_loadu_ps(out + 8), hi);
        }
        _mm256_storeu_ps(out, lo);
        _mm256_storeu_ps(out + 8, hi);
        out += output_m_stride;
    };
    store_row(s00, s01);
    store_row(s10, s11);
    store_row(s20, s21);
    store_row(s30, s31);
    store_row(s40, s41);
    store_row(s50, s51);
}

// Covers 1/2-column N remainders for 1/2/3-row unpacked tiles. Low register
// pressure lets the compiler keep all accumulators in YMM.
template<int Rows, int Cols>
void ComputeF32UnpackedResidualTileAvx2(const float* lhs, int64_t lhs_m_stride,
                                        const float* rhs, int64_t rhs_n_stride,
                                        int64_t k, float* out,
                                        int64_t out_m_stride) noexcept {
    static_assert(Rows >= 1 && Rows <= 3);
    static_assert(Cols == 1 || Cols == 2);
    __m256 acc[Rows][Cols]{};

    int64_t inner = 0;
    for (; inner + 8 <= k; inner += 8) {
        __m256 a[Rows];
        for (int row = 0; row < Rows; ++row) {
            a[row] = _mm256_loadu_ps(lhs + row * lhs_m_stride + inner);
        }

        for (int col = 0; col < Cols; ++col) {
            const __m256 b = _mm256_loadu_ps(rhs + col * rhs_n_stride + inner);
            for (int row = 0; row < Rows; ++row) {
                acc[row][col] = _mm256_fmadd_ps(a[row], b, acc[row][col]);
            }
        }
    }

    float sums[Rows][Cols];
    for (int row = 0; row < Rows; ++row) {
        for (int col = 0; col < Cols; ++col) {
            sums[row][col] = HorizontalSumAvx2(acc[row][col]);
        }
    }

    for (; inner < k; ++inner) {
        for (int row = 0; row < Rows; ++row) {
            const float input = lhs[row * lhs_m_stride + inner];
            for (int col = 0; col < Cols; ++col) {
                sums[row][col] += input * rhs[col * rhs_n_stride + inner];
            }
        }
    }

    for (int row = 0; row < Rows; ++row) {
        for (int col = 0; col < Cols; ++col) {
            out[row * out_m_stride + col] = sums[row][col];
        }
    }
}

// Computes one 1-row x 4-column K-contiguous tile and overwrites the output.
// Four outputs share the LHS vector loads with two accumulator chains each.
void ComputeF32UnpackedTile1x4Avx2(const float* lhs, const float* rhs,
                                   int64_t rhs_n_stride, int64_t k,
                                   float* out) noexcept {
    const float* const r0 = rhs;
    const float* const r1 = r0 + rhs_n_stride;
    const float* const r2 = r1 + rhs_n_stride;
    const float* const r3 = r2 + rhs_n_stride;

    __m256 sum00 = _mm256_setzero_ps();
    __m256 sum01 = _mm256_setzero_ps();
    __m256 sum10 = _mm256_setzero_ps();
    __m256 sum11 = _mm256_setzero_ps();
    __m256 sum20 = _mm256_setzero_ps();
    __m256 sum21 = _mm256_setzero_ps();
    __m256 sum30 = _mm256_setzero_ps();
    __m256 sum31 = _mm256_setzero_ps();

    int64_t inner = 0;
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

    out[0] = o0;
    out[1] = o1;
    out[2] = o2;
    out[3] = o3;
}

// Computes a 2-row x 4-column K-contiguous tile and overwrites the output.
// Two rows share each of four rhs vectors across eight independent sums.
void ComputeF32UnpackedTile2x4Avx2(const float* lhs, int64_t lhs_m_stride,
                                   const float* rhs, int64_t rhs_n_stride,
                                   int64_t k, float* out,
                                   int64_t out_m_stride) noexcept {
    const float* const l0 = lhs;
    const float* const l1 = l0 + lhs_m_stride;
    const float* const r0 = rhs;
    const float* const r1 = r0 + rhs_n_stride;
    const float* const r2 = r1 + rhs_n_stride;
    const float* const r3 = r2 + rhs_n_stride;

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
        const __m256 x0 = _mm256_loadu_ps(l0 + inner);
        const __m256 x1 = _mm256_loadu_ps(l1 + inner);
        const __m256 b0 = _mm256_loadu_ps(r0 + inner);
        s00 = _mm256_fmadd_ps(x0, b0, s00);
        s10 = _mm256_fmadd_ps(x1, b0, s10);
        const __m256 b1 = _mm256_loadu_ps(r1 + inner);
        s01 = _mm256_fmadd_ps(x0, b1, s01);
        s11 = _mm256_fmadd_ps(x1, b1, s11);
        const __m256 b2 = _mm256_loadu_ps(r2 + inner);
        s02 = _mm256_fmadd_ps(x0, b2, s02);
        s12 = _mm256_fmadd_ps(x1, b2, s12);
        const __m256 b3 = _mm256_loadu_ps(r3 + inner);
        s03 = _mm256_fmadd_ps(x0, b3, s03);
        s13 = _mm256_fmadd_ps(x1, b3, s13);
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
        const float x0 = l0[inner];
        const float x1 = l1[inner];
        o00 += x0 * r0[inner];
        o01 += x0 * r1[inner];
        o02 += x0 * r2[inner];
        o03 += x0 * r3[inner];
        o10 += x1 * r0[inner];
        o11 += x1 * r1[inner];
        o12 += x1 * r2[inner];
        o13 += x1 * r3[inner];
    }

    out[0] = o00;
    out[1] = o01;
    out[2] = o02;
    out[3] = o03;
    float* const out1 = out + out_m_stride;
    out1[0] = o10;
    out1[1] = o11;
    out1[2] = o12;
    out1[3] = o13;
}

// Computes a 3-row x 4-column K-contiguous tile and overwrites the output.
// Three rows keep twelve independent accumulator chains live while sharing
// each loaded rhs vector across the three A rows (3 A vectors, 1 B temp).
void ComputeF32UnpackedTile3x4Avx2(const float* lhs, int64_t lhs_m_stride,
                                   const float* rhs, int64_t rhs_n_stride,
                                   int64_t k, float* out,
                                   int64_t out_m_stride) noexcept {
    const float* const l0 = lhs;
    const float* const l1 = l0 + lhs_m_stride;
    const float* const l2 = l1 + lhs_m_stride;
    const float* const r0 = rhs;
    const float* const r1 = r0 + rhs_n_stride;
    const float* const r2 = r1 + rhs_n_stride;
    const float* const r3 = r2 + rhs_n_stride;

    __m256 s00 = _mm256_setzero_ps();
    __m256 s01 = _mm256_setzero_ps();
    __m256 s02 = _mm256_setzero_ps();
    __m256 s03 = _mm256_setzero_ps();
    __m256 s10 = _mm256_setzero_ps();
    __m256 s11 = _mm256_setzero_ps();
    __m256 s12 = _mm256_setzero_ps();
    __m256 s13 = _mm256_setzero_ps();
    __m256 s20 = _mm256_setzero_ps();
    __m256 s21 = _mm256_setzero_ps();
    __m256 s22 = _mm256_setzero_ps();
    __m256 s23 = _mm256_setzero_ps();

    int64_t inner = 0;
    for (; inner + 8 <= k; inner += 8) {
        const __m256 a0 = _mm256_loadu_ps(l0 + inner);
        const __m256 a1 = _mm256_loadu_ps(l1 + inner);
        const __m256 a2 = _mm256_loadu_ps(l2 + inner);
        const __m256 b0 = _mm256_loadu_ps(r0 + inner);
        s00 = _mm256_fmadd_ps(a0, b0, s00);
        s10 = _mm256_fmadd_ps(a1, b0, s10);
        s20 = _mm256_fmadd_ps(a2, b0, s20);
        const __m256 b1 = _mm256_loadu_ps(r1 + inner);
        s01 = _mm256_fmadd_ps(a0, b1, s01);
        s11 = _mm256_fmadd_ps(a1, b1, s11);
        s21 = _mm256_fmadd_ps(a2, b1, s21);
        const __m256 b2 = _mm256_loadu_ps(r2 + inner);
        s02 = _mm256_fmadd_ps(a0, b2, s02);
        s12 = _mm256_fmadd_ps(a1, b2, s12);
        s22 = _mm256_fmadd_ps(a2, b2, s22);
        const __m256 b3 = _mm256_loadu_ps(r3 + inner);
        s03 = _mm256_fmadd_ps(a0, b3, s03);
        s13 = _mm256_fmadd_ps(a1, b3, s13);
        s23 = _mm256_fmadd_ps(a2, b3, s23);
    }

    float o00 = HorizontalSumAvx2(s00);
    float o01 = HorizontalSumAvx2(s01);
    float o02 = HorizontalSumAvx2(s02);
    float o03 = HorizontalSumAvx2(s03);
    float o10 = HorizontalSumAvx2(s10);
    float o11 = HorizontalSumAvx2(s11);
    float o12 = HorizontalSumAvx2(s12);
    float o13 = HorizontalSumAvx2(s13);
    float o20 = HorizontalSumAvx2(s20);
    float o21 = HorizontalSumAvx2(s21);
    float o22 = HorizontalSumAvx2(s22);
    float o23 = HorizontalSumAvx2(s23);
    for (; inner < k; ++inner) {
        const float x0 = l0[inner];
        const float x1 = l1[inner];
        const float x2 = l2[inner];
        const float y0 = r0[inner];
        const float y1 = r1[inner];
        const float y2 = r2[inner];
        const float y3 = r3[inner];
        o00 += x0 * y0;
        o01 += x0 * y1;
        o02 += x0 * y2;
        o03 += x0 * y3;
        o10 += x1 * y0;
        o11 += x1 * y1;
        o12 += x1 * y2;
        o13 += x1 * y3;
        o20 += x2 * y0;
        o21 += x2 * y1;
        o22 += x2 * y2;
        o23 += x2 * y3;
    }

    out[0] = o00;
    out[1] = o01;
    out[2] = o02;
    out[3] = o03;
    float* const out1 = out + out_m_stride;
    out1[0] = o10;
    out1[1] = o11;
    out1[2] = o12;
    out1[3] = o13;
    float* const out2 = out1 + out_m_stride;
    out2[0] = o20;
    out2[1] = o21;
    out2[2] = o22;
    out2[3] = o23;
}

// Covers a Rows x cols unpacked rectangle using full 4-column tiles and
// 2/1-column residual kernels for the N tail.
template<int Rows>
void ComputeF32UnpackedRowBlockAvx2(const float* lhs, int64_t lhs_m_stride,
                                    const float* rhs, int64_t rhs_n_stride,
                                    int64_t k, int64_t cols,
                                    float* out, int64_t out_m_stride) noexcept {
    static_assert(Rows >= 1 && Rows <= 3);
    int64_t col = 0;
    for (; col + kAvx2ColBlock <= cols; col += kAvx2ColBlock) {
        const float* const rhs_col = rhs + col * rhs_n_stride;
        float* const out_col = out + col;
        if constexpr (Rows == 3) {
            ComputeF32UnpackedTile3x4Avx2(
                    lhs, lhs_m_stride, rhs_col, rhs_n_stride, k, out_col, out_m_stride);
        } else if constexpr (Rows == 2) {
            ComputeF32UnpackedTile2x4Avx2(
                    lhs, lhs_m_stride, rhs_col, rhs_n_stride, k, out_col, out_m_stride);
        } else {
            ComputeF32UnpackedTile1x4Avx2(lhs, rhs_col, rhs_n_stride, k, out_col);
        }
    }

    if (col + 2 <= cols) {
        ComputeF32UnpackedResidualTileAvx2<Rows, 2>(
                lhs, lhs_m_stride, rhs + col * rhs_n_stride, rhs_n_stride,
                k, out + col, out_m_stride);
        col += 2;
    }

    if (col < cols) {
        ComputeF32UnpackedResidualTileAvx2<Rows, 1>(
                lhs, lhs_m_stride, rhs + col * rhs_n_stride, rhs_n_stride,
                k, out + col, out_m_stride);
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
        const float* rhss = rhs + k * rhs_k_stride;
        const __m256 low = _mm256_loadu_ps(rhss);
        const __m256 high = _mm256_loadu_ps(rhss + 8);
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
// chains. The 6/4/2/1-row decomposition minimizes B-panel rereads for M tails.
// N-block outer keeps each 16-column B group streaming and the Mx16 C slice
// cache resident across K panels. Candidates can add pack variants without
// changing this driver.
void RunPackedPanelDriverAvx2(const GemmArgs& args, int64_t m_full, int64_t n_full) noexcept {
    AM_DCHECK(m_full >= 0 && m_full <= args.m);
    AM_DCHECK(n_full >= 0 && n_full <= args.n && n_full % kGemmAvx2NR == 0);
    const auto* const lhs = reinterpret_cast<const float*>(args.a);
    auto* const output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_n_stride = args.b_n_stride;
    const int64_t output_m_stride = args.c_m_stride;
    const size_t rhs_row_bytes = static_cast<size_t>(rhs_n_stride) * sizeof(float);

    alignas(32) float buf_b[kGemmAvx2KC * kGemmAvx2NR];

    for (int64_t nb = 0; nb < n_full; nb += kGemmAvx2NR) {
        for (int64_t kb = 0; kb < args.k; kb += kGemmAvx2KC) {
            const int64_t kc_len = std::min(kGemmAvx2KC, args.k - kb);
            const bool accumulate = kb != 0;
            const auto* const b_src = args.b + (nb * rhs_n_stride + kb) * sizeof(float);
            PackGemmBPanelAvx2<F32GemmBOperandOps, false>(b_src, rhs_row_bytes, kc_len, buf_b);
            for (int64_t row = 0; row < m_full;) {
                if (const int64_t remaining = m_full - row; remaining >= kGemmAvx2MR6) {
                    AccumulateF32Tile6x16Avx2(lhs + row * lhs_m_stride + kb,
                                              buf_b,
                                              kc_len,
                                              output_m_stride,
                                              output + row * output_m_stride + nb,
                                              lhs_m_stride,
                                              accumulate);
                    row += kGemmAvx2MR6;
                } else if (remaining >= 4) {
                    AccumulateF32TileNx16Avx2<4>(lhs + row * lhs_m_stride + kb,
                                                 buf_b,
                                                 kc_len,
                                                 output_m_stride,
                                                 output + row * output_m_stride + nb,
                                                 lhs_m_stride,
                                                 accumulate);
                    row += 4;
                } else if (remaining >= 2) {
                    AccumulateF32TileNx16Avx2<2>(
                            lhs + row * lhs_m_stride + kb,
                            buf_b, kc_len, output_m_stride,
                            output + row * output_m_stride + nb,
                            lhs_m_stride, accumulate);
                    row += 2;
                } else {
                    AccumulateF32TileNx16Avx2<1>(
                            lhs + row * lhs_m_stride + kb,
                            buf_b, kc_len, output_m_stride,
                            output + row * output_m_stride + nb,
                            lhs_m_stride, accumulate);
                    row += 1;
                }
            }
        }
    }
}

// Overwrites a nonempty rectangle directly from K-contiguous rhs rows,
// tiling M by 3 rows with specialized 2/1-row remainder kernels.
void RunKContiguousUnpackedDriverAvx2(const GemmArgs& args,
                                      int64_t row_begin, int64_t row_end,
                                      int64_t col_begin, int64_t col_end) noexcept {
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
    while (row + kAvx2UnpackedMR <= row_end) {
        ComputeF32UnpackedRowBlockAvx2<kAvx2UnpackedMR>(lhs + row * lhs_m_stride,
                                                        lhs_m_stride,
                                                        rhs,
                                                        rhs_n_stride,
                                                        args.k,
                                                        cols,
                                                        output + row * output_m_stride,
                                                        output_m_stride);
        row += kAvx2UnpackedMR;
    }

    if (row + 2 <= row_end) {
        ComputeF32UnpackedRowBlockAvx2<2>(lhs + row * lhs_m_stride,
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
        ComputeF32UnpackedRowBlockAvx2<1>(lhs + row * lhs_m_stride,
                                          lhs_m_stride,
                                          rhs,
                                          rhs_n_stride,
                                          args.k,
                                          cols,
                                          output + row * output_m_stride,
                                          output_m_stride);
    }
}

// Covers the 16-aligned N core only; the caller owns the N tail.
void RunNContiguousDriverAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    AM_DCHECK(n_full >= 0 && n_full <= args.n && n_full % kGemmAvx2NR == 0);
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const auto* rhs = reinterpret_cast<const float*>(args.b);
    auto* output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_k_stride = args.b_k_stride;
    const int64_t output_m_stride = args.c_m_stride;
    // Limit the number of strided rhs rows touched before advancing N.
    for (int64_t kb = 0; kb < args.k;) {
        constexpr int64_t kKPanel = 128;
        const int64_t depth = std::min(kKPanel, args.k - kb);
        for (int64_t col = 0; col < n_full; col += kGemmAvx2NR) {
            const float* rhss = rhs + kb * rhs_k_stride + col;
            int64_t row = 0;
            while (row + 4 <= args.m) {
                AccumulateF32NContiguousTileAvx2<4>(
                        lhs + row * lhs_m_stride + kb, rhss,
                        output + row * output_m_stride + col,
                        lhs_m_stride, rhs_k_stride,
                        output_m_stride, depth, kb == 0);
                row += 4;
            }

            if (row + 2 <= args.m) {
                AccumulateF32NContiguousTileAvx2<2>(
                        lhs + row * lhs_m_stride + kb, rhss,
                        output + row * output_m_stride + col,
                        lhs_m_stride, rhs_k_stride,
                        output_m_stride, depth, kb == 0);
                row += 2;
            }

            if (row < args.m) {
                AccumulateF32NContiguousTileAvx2<1>(
                        lhs + row * lhs_m_stride + kb, rhss,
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
// overwrites the N and M tails with the unpacked driver. The core must
// write every element of the rectangle itself: its first K panel overwrites
// the output and later panels accumulate into it. Keep it out of line to limit
// code size in the dispatcher.
AM_NOINLINE void RunPackedPanelWithUnpackedTailsAvx2(const GemmArgs& args,
                                                     int64_t m_full,
                                                     int64_t n_full) noexcept {
    AM_DCHECK(m_full >= 0 && m_full <= args.m);
    AM_DCHECK(n_full >= 0 && n_full <= args.n);

    RunPackedPanelDriverAvx2(args, m_full, n_full);
    if (n_full < args.n) {
        RunKContiguousUnpackedDriverAvx2(
                args, 0, m_full, n_full, args.n);
    }

    if (m_full < args.m) {
        RunKContiguousUnpackedDriverAvx2(
                args, m_full, args.m, 0, args.n);
    }
}

void RunKContiguousPlanAvx2(const GemmArgs& args, const F32Avx2Plan& plan) noexcept {
    if (plan.strategy == F32Avx2Strategy::kUnpackedFullN) {
        RunKContiguousUnpackedDriverAvx2(args, 0, args.m, 0, args.n);
        return;
    }

    if (plan.strategy == F32Avx2Strategy::kUnpackedNBlock16) {
        int64_t col = 0;
        while (col < args.n) {
            const int64_t col_end = col + std::min(kF32Avx2NBlock, args.n - col);
            RunKContiguousUnpackedDriverAvx2(args, 0, args.m, col, col_end);
            col = col_end;
        }
        return;
    }

    AM_DCHECK(plan.strategy == F32Avx2Strategy::kPackedPanel);
    RunPackedPanelWithUnpackedTailsAvx2(args, plan.m_full, plan.n_full);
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
    RunGemmA32B32Scalar(tail);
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
void RunGemmA32B32RhsKContiguousAvx2(const GemmArgs& args) noexcept {
    AM_DCHECK(args.m > 0 && args.n > 0 && args.k > 0);
    AM_DCHECK(args.a_k_stride == 1 && args.b_k_stride == 1 && args.c_n_stride == 1);
    RunKContiguousPlanAvx2(args, PlanF32KContiguousAvx2(args));
}

AM_GEMM_AVX2_KEEP_CALL_BOUNDARY
void RunGemmA32B32RhsNContiguousAvx2(const GemmArgs& args) noexcept {
    AM_DCHECK(args.m > 0 && args.n > 0 && args.k > 0);
    AM_DCHECK(args.a_k_stride == 1 && args.b_n_stride == 1 && args.c_n_stride == 1);
    RunNContiguousPlanAvx2(args, AlignedF32NContiguousColumnsAvx2(args));
}

#undef AM_GEMM_AVX2_KEEP_CALL_BOUNDARY
#endif

} // namespace aethermind::cpu::detail
