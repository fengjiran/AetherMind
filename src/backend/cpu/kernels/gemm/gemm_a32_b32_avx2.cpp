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
///      PlanF32NContiguousAvx2 in gemm_a32_b32_policy.h; plan structs carry the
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

constexpr int64_t kAvx2UnpackedMR = 3;
constexpr int64_t kAvx2ColBlock = 4;
constexpr int64_t kNContiguousSmallMKC = 64;

static_assert(kF32Avx2PanelNBlock == kGemmAvx2NR);
static_assert(kF32Avx2SmallMNBlock % 8 == 0);

// NOLINTBEGIN(portability-simd-intrinsics)

// ---- L2 primitives --------------------------------------------------------
// Single-tile intrinsics; callers pass validated typed pointers and strides.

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

__m256i MakeNContiguousTailMask(int64_t active_lanes) noexcept {
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(active_lanes)), lanes);
}

void RunNContiguousTailColumn8Avx2(const float* lhs, const float* rhs, float* output,
                                   int64_t m, int64_t lhs_m_stride, int64_t rhs_k_stride,
                                   int64_t output_m_stride, int64_t depth,
                                   bool accumulate, __m256i mask) noexcept {
    for (int64_t row = 0; row < m;) {
        if (const int64_t remaining = m - row; remaining >= kGemmAvx2MR6) {
            AccumulateF32NContiguousTileNx8Avx2<kGemmAvx2MR6, 4>(
                    lhs + row * lhs_m_stride, rhs, output + row * output_m_stride,
                    lhs_m_stride, rhs_k_stride, output_m_stride, depth, accumulate, mask);
            row += kGemmAvx2MR6;
        } else if (remaining >= 4) {
            AccumulateF32NContiguousTileNx8Avx2<4, 4>(
                    lhs + row * lhs_m_stride, rhs, output + row * output_m_stride,
                    lhs_m_stride, rhs_k_stride, output_m_stride, depth, accumulate, mask);
            row += 4;
        } else if (remaining >= 2) {
            AccumulateF32NContiguousTileNx8Avx2<2, 4>(
                    lhs + row * lhs_m_stride, rhs, output + row * output_m_stride,
                    lhs_m_stride, rhs_k_stride, output_m_stride, depth, accumulate, mask);
            row += 2;
        } else {
            AccumulateF32NContiguousTileNx8Avx2<1, 4>(
                    lhs + row * lhs_m_stride, rhs, output + row * output_m_stride,
                    lhs_m_stride, rhs_k_stride, output_m_stride, depth, accumulate, mask);
            row += 1;
        }
    }
}

// Exact 1/2/3-row x 32-column N-contiguous tiles for the small-M strategy.
// Four 8-wide vectors per row replace the 2/1-row split, so each B stripe is
// read once and the wider contiguous row access amortizes bounded K panels.
// `accumulate=false` overwrites the first panel; later panels add at store time.
template<int Rows, int KUnroll = 2>
void AccumulateF32SmallMTileNx32Avx2(const float* buf_a,
                                     const float* buf_b,
                                     float* output,
                                     int64_t lhs_m_stride,
                                     int64_t rhs_k_stride,
                                     int64_t output_m_stride,
                                     int64_t kc_len,
                                     bool accumulate) noexcept {
    static_assert(Rows >= 1 && Rows <= 3);
    static_assert(KUnroll == 1 || KUnroll == 2 || KUnroll == 4);
    const float* const r0 = buf_a;
    const float* r1 = nullptr;
    const float* r2 = nullptr;
    if constexpr (Rows >= 2) {
        r1 = r0 + lhs_m_stride;
    }

    if constexpr (Rows >= 3) {
        r2 = r1 + lhs_m_stride;
    }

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

    auto update_row = [](const float* lhs, const __m256& b0, const __m256& b1,
                         const __m256& b2, const __m256& b3, __m256& s0, __m256& s1,
                         __m256& s2, __m256& s3) noexcept {
        const __m256 a = _mm256_broadcast_ss(lhs);
        s0 = _mm256_fmadd_ps(a, b0, s0);
        s1 = _mm256_fmadd_ps(a, b1, s1);
        s2 = _mm256_fmadd_ps(a, b2, s2);
        s3 = _mm256_fmadd_ps(a, b3, s3);
    };

    auto update_accumulator = [](const float* lhs, const __m256& b,
                                 __m256& s) noexcept {
        const __m256 a = _mm256_broadcast_ss(lhs);
        s = _mm256_fmadd_ps(a, b, s);
    };

    const float* b_row = buf_b;
    auto process_k = [&](int64_t inner_k) noexcept {
        if constexpr (Rows == 3) {
            const __m256 b0 = _mm256_loadu_ps(b_row);
            update_accumulator(r0 + inner_k, b0, s00);
            update_accumulator(r1 + inner_k, b0, s10);
            update_accumulator(r2 + inner_k, b0, s20);
            const __m256 b1 = _mm256_loadu_ps(b_row + 8);
            update_accumulator(r0 + inner_k, b1, s01);
            update_accumulator(r1 + inner_k, b1, s11);
            update_accumulator(r2 + inner_k, b1, s21);
            const __m256 b2 = _mm256_loadu_ps(b_row + 16);
            update_accumulator(r0 + inner_k, b2, s02);
            update_accumulator(r1 + inner_k, b2, s12);
            update_accumulator(r2 + inner_k, b2, s22);
            const __m256 b3 = _mm256_loadu_ps(b_row + 24);
            update_accumulator(r0 + inner_k, b3, s03);
            update_accumulator(r1 + inner_k, b3, s13);
            update_accumulator(r2 + inner_k, b3, s23);
        } else {
            const __m256 b0 = _mm256_loadu_ps(b_row);
            const __m256 b1 = _mm256_loadu_ps(b_row + 8);
            const __m256 b2 = _mm256_loadu_ps(b_row + 16);
            const __m256 b3 = _mm256_loadu_ps(b_row + 24);
            update_row(r0 + inner_k, b0, b1, b2, b3, s00, s01, s02, s03);
            if constexpr (Rows >= 2) {
                update_row(r1 + inner_k, b0, b1, b2, b3, s10, s11, s12, s13);
            }
        }
        b_row += rhs_k_stride;
    };

    int64_t k = 0;
    for (; k + KUnroll <= kc_len; k += KUnroll) {
        process_k(k);
        if constexpr (KUnroll >= 2) {
            process_k(k + 1);
        }

        if constexpr (KUnroll >= 4) {
            process_k(k + 2);
            process_k(k + 3);
        }
    }

    for (; k < kc_len; ++k) {
        process_k(k);
    }

    float* out = output;
    auto store_row = [&](__m256 s0, __m256 s1, __m256 s2, __m256 s3) noexcept {
        if (accumulate) {
            s0 = _mm256_add_ps(_mm256_loadu_ps(out), s0);
            s1 = _mm256_add_ps(_mm256_loadu_ps(out + 8), s1);
            s2 = _mm256_add_ps(_mm256_loadu_ps(out + 16), s2);
            s3 = _mm256_add_ps(_mm256_loadu_ps(out + 24), s3);
        }
        _mm256_storeu_ps(out, s0);
        _mm256_storeu_ps(out + 8, s1);
        _mm256_storeu_ps(out + 16, s2);
        _mm256_storeu_ps(out + 24, s3);
        out += output_m_stride;
    };

    store_row(s00, s01, s02, s03);
    if constexpr (Rows >= 2) {
        store_row(s10, s11, s12, s13);
    }

    if constexpr (Rows == 3) {
        store_row(s20, s21, s22, s23);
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
void RunPackedPanelDriverAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    AM_DCHECK(n_full >= 0 && n_full <= args.n && n_full % kGemmAvx2NR == 0);
    const auto* const lhs = reinterpret_cast<const float*>(args.a);
    auto* const output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_n_stride = args.b_n_stride;
    const int64_t output_m_stride = args.c_m_stride;
    const size_t rhs_row_bytes = static_cast<size_t>(rhs_n_stride) * sizeof(float);

    alignas(32) float buf_b[kGemmAvx2KContiguousKC * kGemmAvx2NR];

    for (int64_t nb = 0; nb < n_full; nb += kGemmAvx2NR) {
        for (int64_t kb = 0; kb < args.k; kb += kGemmAvx2KContiguousKC) {
            const int64_t kc_len = std::min(kGemmAvx2KContiguousKC, args.k - kb);
            const bool accumulate = kb != 0;
            const auto* const b_src = args.b + (nb * rhs_n_stride + kb) * sizeof(float);
            PackGemmBPanelAvx2<F32GemmBOperandOps, false>(b_src, rhs_row_bytes, kc_len, buf_b);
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
        const int64_t kc_len = std::min(kGemmAvx2NContiguousKC, args.k - kb);
        const bool accumulate = kb != 0;
        for (int64_t col = 0; col < n_full; col += kGemmAvx2NR) {
            const float* rhs_block = rhs + kb * rhs_k_stride + col;
            for (int64_t row = 0; row < args.m;) {
                if (const int64_t remaining = args.m - row; remaining >= kGemmAvx2MR6) {
                    AccumulateF32TileNx16Avx2<kGemmAvx2MR6, 2>(
                            lhs + row * lhs_m_stride + kb,
                            rhs_block,
                            kc_len,
                            output_m_stride,
                            output + row * output_m_stride + col,
                            lhs_m_stride,
                            rhs_k_stride,
                            accumulate);
                    row += kGemmAvx2MR6;
                } else if (remaining >= 4) {
                    AccumulateF32TileNx16Avx2<4, 2>(
                            lhs + row * lhs_m_stride + kb,
                            rhs_block,
                            kc_len,
                            output_m_stride,
                            output + row * output_m_stride + col,
                            lhs_m_stride,
                            rhs_k_stride,
                            accumulate);
                    row += 4;
                } else if (remaining >= 2) {
                    AccumulateF32TileNx16Avx2<2>(
                            lhs + row * lhs_m_stride + kb,
                            rhs_block,
                            kc_len,
                            output_m_stride,
                            output + row * output_m_stride + col,
                            lhs_m_stride,
                            rhs_k_stride,
                            accumulate);
                    row += 2;
                } else {
                    AccumulateF32TileNx16Avx2<1>(
                            lhs + row * lhs_m_stride + kb,
                            rhs_block,
                            kc_len,
                            output_m_stride,
                            output + row * output_m_stride + col,
                            lhs_m_stride,
                            rhs_k_stride,
                            accumulate);
                    row += 1;
                }
            }
        }
        kb += kc_len;
    }
}

AM_NOINLINE void RunNContiguousMaskedTailAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    const int64_t tail_cols = args.n - n_full;
    AM_DCHECK(tail_cols > 0 && tail_cols < kGemmAvx2NR);
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const auto* rhs = reinterpret_cast<const float*>(args.b);
    auto* output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_k_stride = args.b_k_stride;
    const int64_t output_m_stride = args.c_m_stride;
    const int64_t first_tail_cols = std::min<int64_t>(tail_cols, 8);
    const __m256i first_tail_mask = MakeNContiguousTailMask(first_tail_cols);
    __m256i second_tail_mask = _mm256_setzero_si256();
    if (tail_cols > 8) {
        second_tail_mask = MakeNContiguousTailMask(tail_cols - 8);
    }

    for (int64_t kb = 0; kb < args.k;) {
        const int64_t kc_len = std::min(kGemmAvx2NContiguousKC, args.k - kb);
        const bool accumulate = kb != 0;
        const float* tail_rhs = rhs + kb * rhs_k_stride + n_full;
        float* tail_output = output + n_full;
        const float* lhs_at_kb = lhs + kb;
        RunNContiguousTailColumn8Avx2(
                lhs_at_kb, tail_rhs, tail_output, args.m,
                lhs_m_stride, rhs_k_stride, output_m_stride, kc_len,
                accumulate, first_tail_mask);
        if (tail_cols > 8) {
            RunNContiguousTailColumn8Avx2(
                    lhs_at_kb, tail_rhs + 8, tail_output + 8, args.m,
                    lhs_m_stride, rhs_k_stride, output_m_stride, kc_len,
                    accumulate, second_tail_mask);
        }
        kb += kc_len;
    }
}

// ---- L4 orchestration -----------------------------------------------------

// Runs the blocked core over the full M and aligned n_full rectangle, then
// overwrites the N tail with the unpacked driver. The core must write every
// element of the rectangle itself: its first K panel overwrites the output and
// later panels accumulate into it. Keep it out of line to limit code size in
// the dispatcher.
AM_NOINLINE void RunPackedPanelWithUnpackedTailsAvx2(const GemmArgs& args,
                                                     int64_t n_full) noexcept {
    AM_DCHECK(n_full >= 0 && n_full <= args.n);
    RunPackedPanelDriverAvx2(args, n_full);
    if (n_full < args.n) {
        RunKContiguousUnpackedDriverAvx2(
                args, 0, args.m, n_full, args.n);
    }
}

void RunKContiguousPlanAvx2(const GemmArgs& args, const F32KContiguousPlan& plan) noexcept {
    if (plan.strategy == F32KContiguousStrategy::kUnpackedFullN) {
        RunKContiguousUnpackedDriverAvx2(args, 0, args.m, 0, args.n);
        return;
    }

    if (plan.strategy == F32KContiguousStrategy::kUnpackedNBlock16) {
        int64_t col = 0;
        while (col < args.n) {
            const int64_t col_end = col + std::min(kF32Avx2PanelNBlock, args.n - col);
            RunKContiguousUnpackedDriverAvx2(args, 0, args.m, col, col_end);
            col = col_end;
        }
        return;
    }

    AM_DCHECK(plan.strategy == F32KContiguousStrategy::kPackedPanel);
    RunPackedPanelWithUnpackedTailsAvx2(args, plan.n_full);
}

// Covers the 32-column aligned N core of the small-M strategy; the caller owns
// the remainder.
AM_NOINLINE void RunNContiguousSmallMDriverAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    AM_DCHECK(args.m >= 1 && args.m <= kF32Avx2SmallMMaxM);
    AM_DCHECK(n_full >= 0 && n_full <= args.n && n_full % kF32Avx2SmallMNBlock == 0);
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const auto* rhs = reinterpret_cast<const float*>(args.b);
    auto* output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_k_stride = args.b_k_stride;
    const int64_t output_m_stride = args.c_m_stride;

    for (int64_t kb = 0; kb < args.k;) {
        const int64_t kc_len = std::min(kNContiguousSmallMKC, args.k - kb);
        const bool accumulate = kb != 0;
        for (int64_t col = 0; col < n_full; col += kF32Avx2SmallMNBlock) {
            const float* const lhs_row = lhs + kb;
            const float* const rhs_block = rhs + kb * rhs_k_stride + col;
            float* const output_block = output + col;
            if (args.m == 1) {
                AccumulateF32SmallMTileNx32Avx2<1, 2>(lhs_row,
                                                      rhs_block,
                                                      output_block,
                                                      lhs_m_stride,
                                                      rhs_k_stride,
                                                      output_m_stride,
                                                      kc_len,
                                                      accumulate);
            } else if (args.m == 2) {
                AccumulateF32SmallMTileNx32Avx2<2, 2>(lhs_row,
                                                      rhs_block,
                                                      output_block,
                                                      lhs_m_stride,
                                                      rhs_k_stride,
                                                      output_m_stride,
                                                      kc_len,
                                                      accumulate);
            } else {
                AccumulateF32SmallMTileNx32Avx2<3, 2>(lhs_row,
                                                      rhs_block,
                                                      output_block,
                                                      lhs_m_stride,
                                                      rhs_k_stride,
                                                      output_m_stride,
                                                      kc_len,
                                                      accumulate);
            }
        }
        kb += kc_len;
    }
}

// Covers the 16-column core block of a small-M strategy remainder without
// adding another caller to the blocked driver, keeping that driver's inline
// shape unchanged for the general M path.
AM_NOINLINE void RunNContiguousSmallMRemainderCoreAvx2(const GemmArgs& args,
                                                       int64_t col_offset) noexcept {
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const auto* rhs = reinterpret_cast<const float*>(args.b);
    auto* output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_k_stride = args.b_k_stride;
    const int64_t output_m_stride = args.c_m_stride;

    for (int64_t kb = 0; kb < args.k;) {
        const int64_t kc_len = std::min(kGemmAvx2NContiguousKC, args.k - kb);
        const bool accumulate = kb != 0;
        const float* const lhs_block = lhs + kb;
        const float* const rhs_block = rhs + kb * rhs_k_stride + col_offset;
        float* const output_block = output + col_offset;
        if (args.m == 1) {
            AccumulateF32TileNx16Avx2<1>(
                    lhs_block, rhs_block, kc_len, output_m_stride, output_block,
                    lhs_m_stride, rhs_k_stride, accumulate);
        } else if (args.m == 2) {
            AccumulateF32TileNx16Avx2<2>(
                    lhs_block, rhs_block, kc_len, output_m_stride, output_block,
                    lhs_m_stride, rhs_k_stride, accumulate);
        } else {
            AccumulateF32TileNx16Avx2<2>(
                    lhs_block, rhs_block, kc_len, output_m_stride, output_block,
                    lhs_m_stride, rhs_k_stride, accumulate);
            AccumulateF32TileNx16Avx2<1>(
                    lhs_block + 2 * lhs_m_stride, rhs_block, kc_len, output_m_stride,
                    output_block + 2 * output_m_stride, lhs_m_stride, rhs_k_stride,
                    accumulate);
        }
        kb += kc_len;
    }
}

// Covers fewer than 32 remainder columns left by the small-M strategy: one
// 16-column core block when present, then the masked 8-column tail tile.
AM_NOINLINE void RunNContiguousSmallMRemainderAvx2(const GemmArgs& args,
                                                   int64_t covered_cols) noexcept {
    const int64_t tail_cols = args.n - covered_cols;
    AM_DCHECK(tail_cols > 0 && tail_cols < kF32Avx2SmallMNBlock);
    const int64_t tail_core = tail_cols - tail_cols % kGemmAvx2NR;
    if (tail_core > 0) {
        RunNContiguousSmallMRemainderCoreAvx2(args, covered_cols);
    }
    if (tail_core < tail_cols) {
        GemmArgs tail = args;
        tail.n = tail_cols - tail_core;
        tail.b = reinterpret_cast<const std::byte*>(
                reinterpret_cast<const float*>(args.b) + covered_cols + tail_core);
        tail.c = reinterpret_cast<std::byte*>(
                reinterpret_cast<float*>(args.c) + covered_cols + tail_core);
        RunNContiguousMaskedTailAvx2(tail, 0);
    }
}

void RunNContiguousPlanAvx2(const GemmArgs& args, const F32NContiguousPlan& plan) noexcept {
    switch (plan.strategy) {
        case F32NContiguousStrategy::kSmallM:
            if (plan.n_full > 0) {
                RunNContiguousSmallMDriverAvx2(args, plan.n_full);
            }

            if (plan.n_full < args.n) {
                RunNContiguousSmallMRemainderAvx2(args, plan.n_full);
            }
            return;
        case F32NContiguousStrategy::kBlockedPanel:
            RunNContiguousDriverAvx2(args, plan.n_full);
            if (plan.n_full < args.n) {
                RunNContiguousMaskedTailAvx2(args, plan.n_full);
            }
            return;
        case F32NContiguousStrategy::kMaskedTailOnly:
            AM_DCHECK(plan.n_full == 0);
            RunNContiguousMaskedTailAvx2(args, 0);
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
void RunGemmA32B32RhsKContiguousAvx2(const GemmArgs& args) noexcept {
    AM_DCHECK(args.m > 0 && args.n > 0 && args.k > 0);
    AM_DCHECK(args.a_k_stride == 1 && args.b_k_stride == 1 && args.c_n_stride == 1);
    RunKContiguousPlanAvx2(args, PlanF32KContiguousAvx2(args));
}

AM_GEMM_AVX2_KEEP_CALL_BOUNDARY
void RunGemmA32B32RhsNContiguousAvx2(const GemmArgs& args) noexcept {
    AM_DCHECK(args.m > 0 && args.n > 0 && args.k > 0);
    AM_DCHECK(args.a_k_stride == 1 && args.b_n_stride == 1 && args.c_n_stride == 1);
    RunNContiguousPlanAvx2(args, PlanF32NContiguousAvx2(args));
}

#undef AM_GEMM_AVX2_KEEP_CALL_BOUNDARY
#endif

} // namespace aethermind::cpu::detail
