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
constexpr int64_t kKContigPackBMacroPanelNC = 64;
constexpr int64_t kKContigPackBMacroPanelMC = 96;
constexpr int64_t kNContigTinyMKC = 64;

static_assert(kF32Avx2NBlock == kGemmAvx2NR);
static_assert(kF32Avx2TinyMNBlock % 8 == 0);
static_assert(kKContigPackBMacroPanelNC % kGemmAvx2NR == 0);
static_assert(kKContigPackBMacroPanelMC % kGemmAvx2MR6 == 0);

// NOLINTBEGIN(portability-simd-intrinsics)

// ---- K-contiguous branch --------------------------------------------------

// ---- L3 drivers -----------------------------------------------------------
// Blocking over output extents. No scalar/reference fallback and no capability
// checks; the entry or an L4 helper owns both.

// Overwrites all M rows of the nc columns starting at nb directly from
// K-contiguous rhs rows, tiling M by 3 rows with 2/1-row remainder kernels.
void RunKContigRawRowsAvx2(const GemmArgs& args, int64_t nb, int64_t nc) noexcept {
    AM_DCHECK(nb >= 0 && nc > 0 && nb + nc <= args.n);
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_n_stride = args.b_n_stride;
    const int64_t output_m_stride = args.c_m_stride;
    const auto* rhs = reinterpret_cast<const float*>(args.b) + nb * rhs_n_stride;
    auto* output = reinterpret_cast<float*>(args.c) + nb;
    int64_t row = 0;
    for (; row + kAvx2RowMR <= args.m; row += kAvx2RowMR) {
        ComputeF32KContigBlockAvx2<kAvx2RowMR>(lhs + row * lhs_m_stride,
                                               rhs,
                                               output + row * output_m_stride,
                                               lhs_m_stride,
                                               rhs_n_stride,
                                               output_m_stride,
                                               args.k,
                                               nc);
    }

    if (row + 2 <= args.m) {
        ComputeF32KContigBlockAvx2<2>(lhs + row * lhs_m_stride,
                                      rhs,
                                      output + row * output_m_stride,
                                      lhs_m_stride,
                                      rhs_n_stride,
                                      output_m_stride,
                                      args.k,
                                      nc);
        row += 2;
    }

    if (row < args.m) {
        ComputeF32KContigBlockAvx2<1>(lhs + row * lhs_m_stride,
                                      rhs,
                                      output + row * output_m_stride,
                                      lhs_m_stride,
                                      rhs_n_stride,
                                      output_m_stride,
                                      args.k,
                                      nc);
    }
}

// The production 6x16 micro-kernel keeps twelve independent accumulator
// chains. The three-layer core keeps each 16-column B group streaming and the
// Mx16 C slice cache resident across K blocks.
AM_NOINLINE void RunKContigPackBMicroPanelDriverAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    AM_DCHECK(n_full >= 0 && n_full <= args.n && n_full % kGemmAvx2NR == 0);
    const auto* const lhs = reinterpret_cast<const float*>(args.a);
    auto* const output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_n_stride = args.b_n_stride;
    const int64_t output_m_stride = args.c_m_stride;
    const size_t rhs_row_bytes = static_cast<size_t>(rhs_n_stride) * sizeof(float);

    // 32KB
    alignas(32) float buf_b[kGemmAvx2PanelKC * kGemmAvx2NR];

    for (int64_t nb = 0; nb < n_full; nb += kGemmAvx2NR) {
        for (int64_t kb = 0; kb < args.k; kb += kGemmAvx2PanelKC) {
            const int64_t kc = std::min(kGemmAvx2PanelKC, args.k - kb);
            const bool accumulate = kb != 0;
            const auto* const b_src = args.b + (nb * rhs_n_stride + kb) * sizeof(float);
            BuildGemmBKMajorAvx2<F32GemmBOperandOps, false>(b_src, rhs_row_bytes, kc, buf_b);
            for (int64_t row = 0; row < args.m;) {
                const float* const a_row = lhs + row * lhs_m_stride + kb;
                float* const c_row = output + row * output_m_stride + nb;
                if (const int64_t remaining = args.m - row; remaining >= kGemmAvx2MR6) {
                    AccumulateF32TileNx16Avx2<kGemmAvx2MR6, 1>(
                            a_row,
                            buf_b,
                            c_row,
                            lhs_m_stride,
                            kGemmAvx2NR,
                            output_m_stride,
                            kc,
                            accumulate);
                    row += kGemmAvx2MR6;
                } else if (remaining >= 4) {
                    AccumulateF32TileNx16Avx2<4>(
                            a_row,
                            buf_b,
                            c_row,
                            lhs_m_stride,
                            kGemmAvx2NR,
                            output_m_stride,
                            kc,
                            accumulate);
                    row += 4;
                } else if (remaining >= 3) {
                    AccumulateF32TileNx16Avx2<3>(
                            a_row,
                            buf_b,
                            c_row,
                            lhs_m_stride,
                            kGemmAvx2NR,
                            output_m_stride,
                            kc,
                            accumulate);
                    row += 3;
                } else if (remaining >= 2) {
                    AccumulateF32TileNx16Avx2<2>(
                            a_row,
                            buf_b,
                            c_row,
                            lhs_m_stride,
                            kGemmAvx2NR,
                            output_m_stride,
                            kc,
                            accumulate);
                    row += 2;
                } else {
                    AccumulateF32TileNx16Avx2<1>(
                            a_row,
                            buf_b,
                            c_row,
                            lhs_m_stride,
                            kGemmAvx2NR,
                            output_m_stride,
                            kc,
                            accumulate);
                    row += 1;
                }
            }
        }
    }
}

// The five-layer K-contiguous blocked driver traverses
// Nc(64) -> Kc(512) -> Mc(96) -> Nr(16) -> Mr(6/4/3/2/1). Each (Nc, Kc) panel
// packs its 16-column B micro-panels once into a stack buffer before the Mc
// loop, so the packed B data is reused across all M rows and each Mc x Kc A
// block serves all Nr column groups.
AM_NOINLINE void RunKContigPackBMacroPanelDriverAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    AM_DCHECK(n_full >= 0 && n_full <= args.n && n_full % kGemmAvx2NR == 0);
    const auto* const lhs = reinterpret_cast<const float*>(args.a);
    auto* const output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_n_stride = args.b_n_stride;
    const int64_t output_m_stride = args.c_m_stride;
    const size_t rhs_row_bytes = static_cast<size_t>(rhs_n_stride) * sizeof(float);

    alignas(64) float packed_b[kKContigPackBMacroPanelNC * kGemmAvx2PanelKC];

    for (int64_t nb = 0; nb < n_full; nb += kKContigPackBMacroPanelNC) {
        const int64_t nc = std::min(kKContigPackBMacroPanelNC, n_full - nb);
        for (int64_t kb = 0; kb < args.k; kb += kGemmAvx2PanelKC) {
            const int64_t kc = std::min(kGemmAvx2PanelKC, args.k - kb);
            const bool accumulate = kb != 0;
            for (int64_t col_offset = 0; col_offset < nc; col_offset += kGemmAvx2NR) {
                const auto* const b_src =
                        args.b + ((nb + col_offset) * rhs_n_stride + kb) * sizeof(float);
                BuildGemmBKMajorAvx2<F32GemmBOperandOps, false>(
                        b_src,
                        rhs_row_bytes,
                        kc,
                        packed_b + col_offset / kGemmAvx2NR * kc * kGemmAvx2NR);
            }

            for (int64_t mb = 0; mb < args.m; mb += kKContigPackBMacroPanelMC) {
                const int64_t row_end = std::min(mb + kKContigPackBMacroPanelMC, args.m);
                for (int64_t col = nb; col < nb + nc; col += kGemmAvx2NR) {
                    const float* const buf_b =
                            packed_b + (col - nb) / kGemmAvx2NR * kc * kGemmAvx2NR;
                    for (int64_t row = mb; row < row_end;) {
                        const float* const a_row = lhs + row * lhs_m_stride + kb;
                        float* const c_row = output + row * output_m_stride + col;
                        if (const int64_t remaining = row_end - row; remaining >= kGemmAvx2MR6) {
                            AccumulateF32TileNx16Avx2<kGemmAvx2MR6, 1>(
                                    a_row,
                                    buf_b,
                                    c_row,
                                    lhs_m_stride,
                                    kGemmAvx2NR,
                                    output_m_stride,
                                    kc,
                                    accumulate);
                            row += kGemmAvx2MR6;
                        } else if (remaining >= 4) {
                            AccumulateF32TileNx16Avx2<4>(
                                    a_row,
                                    buf_b,
                                    c_row,
                                    lhs_m_stride,
                                    kGemmAvx2NR,
                                    output_m_stride,
                                    kc,
                                    accumulate);
                            row += 4;
                        } else if (remaining >= 3) {
                            AccumulateF32TileNx16Avx2<3>(
                                    a_row,
                                    buf_b,
                                    c_row,
                                    lhs_m_stride,
                                    kGemmAvx2NR,
                                    output_m_stride,
                                    kc,
                                    accumulate);
                            row += 3;
                        } else if (remaining >= 2) {
                            AccumulateF32TileNx16Avx2<2>(
                                    a_row,
                                    buf_b,
                                    c_row,
                                    lhs_m_stride,
                                    kGemmAvx2NR,
                                    output_m_stride,
                                    kc,
                                    accumulate);
                            row += 2;
                        } else {
                            AccumulateF32TileNx16Avx2<1>(
                                    a_row,
                                    buf_b,
                                    c_row,
                                    lhs_m_stride,
                                    kGemmAvx2NR,
                                    output_m_stride,
                                    kc,
                                    accumulate);
                            row += 1;
                        }
                    }
                }
            }
        }
    }
}

// ---- L4 orchestration -----------------------------------------------------

void RunKContigPlanAvx2(const GemmArgs& args, const F32KContigPlan& plan) noexcept {
    switch (plan.strategy) {
        case F32KContigStrategy::kRawRowsFullN:
            RunKContigRawRowsAvx2(args, 0, plan.n_full);
            break;
        case F32KContigStrategy::kRawRowsBlockedN:
            for (int64_t nb = 0; nb < plan.n_full; nb += kF32Avx2NBlock) {
                const int64_t nc = std::min(kF32Avx2NBlock, plan.n_full - nb);
                RunKContigRawRowsAvx2(args, nb, nc);
            }
            break;
        case F32KContigStrategy::kPackBMicroPanel:
            RunKContigPackBMicroPanelDriverAvx2(args, plan.n_full);
            break;
        case F32KContigStrategy::kPackBMacroPanel:
            RunKContigPackBMacroPanelDriverAvx2(args, plan.n_full);
            break;
    }

    if (plan.n_full < args.n) {
        RunKContigRawRowsAvx2(args, plan.n_full, args.n - plan.n_full);
    }
}

// ---- N-contiguous branch --------------------------------------------------

// ---- L2 primitives --------------------------------------------------------
// Single-tile intrinsics; callers pass validated typed pointers and strides.

__m256i MakeTailMaskAvx2(int64_t active_lanes) noexcept {
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(active_lanes)), lanes);
}

template<bool Masked>
void RunNContigRemainder8ColAvx2(const float* buf_a,
                                 const float* buf_b,
                                 float* output,
                                 int64_t rows,
                                 int64_t lhs_m_stride,
                                 int64_t rhs_k_stride,
                                 int64_t output_m_stride,
                                 int64_t kc,
                                 __m256i mask,
                                 bool accumulate) noexcept {
    for (int64_t mb = 0; mb < rows;) {
        const float* const a_row = buf_a + mb * lhs_m_stride;
        float* const c_row = output + mb * output_m_stride;
        if (const int64_t remaining = rows - mb; remaining >= kGemmAvx2MR6) {
            AccumulateF32TileNx8Avx2<kGemmAvx2MR6, 4, Masked>(
                    a_row,
                    buf_b,
                    c_row,
                    lhs_m_stride,
                    rhs_k_stride,
                    output_m_stride,
                    kc,
                    mask,
                    accumulate);
            mb += kGemmAvx2MR6;
        } else if (remaining >= 4) {
            AccumulateF32TileNx8Avx2<4, 4, Masked>(
                    a_row,
                    buf_b,
                    c_row,
                    lhs_m_stride,
                    rhs_k_stride,
                    output_m_stride,
                    kc,
                    mask,
                    accumulate);
            mb += 4;
        } else if (remaining >= 3) {
            AccumulateF32TileNx8Avx2<3, 4, Masked>(
                    a_row,
                    buf_b,
                    c_row,
                    lhs_m_stride,
                    rhs_k_stride,
                    output_m_stride,
                    kc,
                    mask,
                    accumulate);
            mb += 3;
        } else if (remaining >= 2) {
            AccumulateF32TileNx8Avx2<2, 4, Masked>(
                    a_row,
                    buf_b,
                    c_row,
                    lhs_m_stride,
                    rhs_k_stride,
                    output_m_stride,
                    kc,
                    mask,
                    accumulate);
            mb += 2;
        } else {
            AccumulateF32TileNx8Avx2<1, 4, Masked>(
                    a_row,
                    buf_b,
                    c_row,
                    lhs_m_stride,
                    rhs_k_stride,
                    output_m_stride,
                    kc,
                    mask,
                    accumulate);
            mb += 1;
        }
    }
}

// Tiny-M 16-column remainder tile, dispatching the exact 1/2/3-row kernels.
void RunNContigRemainder16ColAvx2(const float* buf_a,
                                  const float* buf_b,
                                  float* output,
                                  int64_t rows,
                                  int64_t lhs_m_stride,
                                  int64_t rhs_k_stride,
                                  int64_t output_m_stride,
                                  int64_t kc,
                                  bool accumulate) noexcept {
    AM_DCHECK(rows >= 1 && rows <= kF32Avx2TinyMaxM);
    if (rows == 1) {
        AccumulateF32TileNx16Avx2<1>(buf_a,
                                     buf_b,
                                     output,
                                     lhs_m_stride,
                                     rhs_k_stride,
                                     output_m_stride,
                                     kc,
                                     accumulate);
    } else if (rows == 2) {
        AccumulateF32TileNx16Avx2<2>(buf_a,
                                     buf_b,
                                     output,
                                     lhs_m_stride,
                                     rhs_k_stride,
                                     output_m_stride,
                                     kc,
                                     accumulate);
    } else {
        AccumulateF32TileNx16Avx2<3>(buf_a,
                                     buf_b,
                                     output,
                                     lhs_m_stride,
                                     rhs_k_stride,
                                     output_m_stride,
                                     kc,
                                     accumulate);
    }
}

// ---- L3 drivers -----------------------------------------------------------
// Blocking over K/N/M extents. No scalar/reference fallback and no capability
// checks; the entry or an L4 helper owns both.

// Store each 16-column block as consecutive 16-float rows in K order.
void PackBPanelAvx2(const float* rhs, int64_t rhs_k_stride,
                    int64_t kc, int64_t nc, float* packed_b) noexcept {
    const int64_t tile_stride = kc * kGemmAvx2NR;
    for (int64_t k = 0; k < kc; ++k) {
        const float* row = rhs + k * rhs_k_stride;
        for (int64_t col = 0; col < nc; col += kGemmAvx2NR) {
            float* out = packed_b + col / kGemmAvx2NR * tile_stride + k * kGemmAvx2NR;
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
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t output_m_stride = args.c_m_stride;
    const int64_t rhs_k_stride = PackB ? kGemmAvx2NR : args.b_k_stride;
    alignas(64) float packed_b[PackB ? kGemmAvx2NContigNC * kGemmAvx2NContigKC : 1];

    for (int64_t nb = 0; nb < n_full; nb += kGemmAvx2NContigNC) {
        const int64_t nc = std::min(kGemmAvx2NContigNC, n_full - nb);
        for (int64_t kb = 0; kb < args.k; kb += kGemmAvx2NContigKC) {
            const int64_t kc = std::min(kGemmAvx2NContigKC, args.k - kb);
            const bool accumulate = kb != 0;
            if constexpr (PackB) {
                PackBPanelAvx2(rhs + kb * args.b_k_stride + nb,
                               args.b_k_stride, kc, nc, packed_b);
            }

            for (int64_t mb = 0; mb < args.m; mb += kGemmAvx2NContigMC) {
                const int64_t mc = std::min(kGemmAvx2NContigMC, args.m - mb);
                for (int64_t col = nb; col < nb + nc; col += kGemmAvx2NR) {
                    const float* buf_b = PackB ? packed_b + (col - nb) * kc
                                               : rhs + kb * args.b_k_stride + col;
                    for (int64_t row = mb; row < mb + mc;) {
                        const float* const a_row = lhs + row * lhs_m_stride + kb;
                        float* const c_row = output + row * output_m_stride + col;
                        if (const int64_t remaining = mb + mc - row; remaining >= kGemmAvx2MR6) {
                            AccumulateF32TileNx16Avx2<kGemmAvx2MR6, 2>(
                                    a_row,
                                    buf_b,
                                    c_row,
                                    lhs_m_stride,
                                    rhs_k_stride,
                                    output_m_stride,
                                    kc,
                                    accumulate);
                            row += kGemmAvx2MR6;
                        } else if (remaining >= 4) {
                            AccumulateF32TileNx16Avx2<4, 2>(
                                    a_row,
                                    buf_b,
                                    c_row,
                                    lhs_m_stride,
                                    rhs_k_stride,
                                    output_m_stride,
                                    kc,
                                    accumulate);
                            row += 4;
                        } else if (remaining >= 2) {
                            AccumulateF32TileNx16Avx2<2>(
                                    a_row,
                                    buf_b,
                                    c_row,
                                    lhs_m_stride,
                                    rhs_k_stride,
                                    output_m_stride,
                                    kc,
                                    accumulate);
                            row += 2;
                        } else {
                            AccumulateF32TileNx16Avx2<1>(
                                    a_row,
                                    buf_b,
                                    c_row,
                                    lhs_m_stride,
                                    rhs_k_stride,
                                    output_m_stride,
                                    kc,
                                    accumulate);
                            row += 1;
                        }
                    }
                }
            }
        }
    }
}

// ---- L4 orchestration -----------------------------------------------------

// Covers the 32-column aligned N core of the tiny-M strategy; the caller owns
// the remainder.
AM_NOINLINE void RunNContigTinyMDriverAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    AM_DCHECK(args.m >= 1 && args.m <= kF32Avx2TinyMaxM);
    AM_DCHECK(n_full >= 0 && n_full <= args.n && n_full % kF32Avx2TinyMNBlock == 0);
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const auto* rhs = reinterpret_cast<const float*>(args.b);
    auto* output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_k_stride = args.b_k_stride;
    const int64_t output_m_stride = args.c_m_stride;

    for (int64_t kb = 0; kb < args.k; kb += kNContigTinyMKC) {
        const int64_t kc = std::min(kNContigTinyMKC, args.k - kb);
        const float* const buf_a = lhs + kb;
        const bool accumulate = kb != 0;
        for (int64_t nb = 0; nb < n_full; nb += kF32Avx2TinyMNBlock) {
            const float* const buf_b = rhs + kb * rhs_k_stride + nb;
            float* const output_block = output + nb;
            if (args.m == 1) {
                AccumulateF32TileNx32Avx2<1, 2>(buf_a,
                                                buf_b,
                                                output_block,
                                                lhs_m_stride,
                                                rhs_k_stride,
                                                output_m_stride,
                                                kc,
                                                accumulate);
            } else if (args.m == 2) {
                AccumulateF32TileNx32Avx2<2, 2>(buf_a,
                                                buf_b,
                                                output_block,
                                                lhs_m_stride,
                                                rhs_k_stride,
                                                output_m_stride,
                                                kc,
                                                accumulate);
            } else {
                AccumulateF32TileNx32Avx2<3, 2>(buf_a,
                                                buf_b,
                                                output_block,
                                                lhs_m_stride,
                                                rhs_k_stride,
                                                output_m_stride,
                                                kc,
                                                accumulate);
            }
        }
    }
}

// Covers the N remainder after n_full in one K panel loop: the tiny-M
// 16-column tile when at least 16 columns remain, followed by full-width and
// masked 8-column tail tiles.
AM_NOINLINE void RunNContigRemainderAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    const int64_t remainder_cols = args.n - n_full;
    AM_DCHECK(remainder_cols > 0 && remainder_cols < kF32Avx2TinyMNBlock);
    const bool has_16_cols = remainder_cols >= kGemmAvx2NR;
    const int64_t tail_cols = remainder_cols - (has_16_cols ? kGemmAvx2NR : 0);
    const int64_t tail_offset = has_16_cols ? kGemmAvx2NR : 0;
    const int64_t full_cols = tail_cols >= 8 ? 8 : 0;
    const int64_t masked_cols = tail_cols - full_cols;
    const __m256i tail_mask = MakeTailMaskAvx2(masked_cols);
    const auto* lhs = reinterpret_cast<const float*>(args.a);
    const auto* rhs = reinterpret_cast<const float*>(args.b);
    auto* output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_k_stride = args.b_k_stride;
    const int64_t output_m_stride = args.c_m_stride;

    for (int64_t kb = 0; kb < args.k; kb += kGemmAvx2NContigKC) {
        const int64_t kc = std::min(kGemmAvx2NContigKC, args.k - kb);
        const bool accumulate = kb != 0;
        const float* const buf_a = lhs + kb;
        const float* const buf_b = rhs + kb * rhs_k_stride + n_full;
        auto* const output_block = output + n_full;

        if (has_16_cols) {
            RunNContigRemainder16ColAvx2(buf_a,
                                         buf_b,
                                         output_block,
                                         args.m,
                                         lhs_m_stride,
                                         rhs_k_stride,
                                         output_m_stride,
                                         kc,
                                         accumulate);
        }

        if (full_cols != 0) {
            RunNContigRemainder8ColAvx2<false>(buf_a,
                                               buf_b + tail_offset,
                                               output_block + tail_offset,
                                               args.m,
                                               lhs_m_stride,
                                               rhs_k_stride,
                                               output_m_stride,
                                               kc,
                                               tail_mask,
                                               accumulate);
        }

        if (masked_cols > 0) {
            RunNContigRemainder8ColAvx2<true>(buf_a,
                                              buf_b + tail_offset + full_cols,
                                              output_block + tail_offset + full_cols,
                                              args.m,
                                              lhs_m_stride,
                                              rhs_k_stride,
                                              output_m_stride,
                                              kc,
                                              tail_mask,
                                              accumulate);
        }
    }
}

void RunNContigPlanAvx2(const GemmArgs& args, const F32NContigPlan& plan) noexcept {
    switch (plan.strategy) {
        case F32NContigStrategy::kTinyM:
            if (plan.n_full > 0) {
                RunNContigTinyMDriverAvx2(args, plan.n_full);
            }
            break;
        case F32NContigStrategy::kBlockedPanel:
            if (ShouldPackB(args)) {
                RunNContigDriverAvx2<true>(args, plan.n_full);
            } else {
                RunNContigDriverAvx2<false>(args, plan.n_full);
            }
            break;
        case F32NContigStrategy::kMaskedTailOnly:
            AM_DCHECK(plan.n_full == 0);
            break;
    }

    if (plan.n_full < args.n) {
        RunNContigRemainderAvx2(args, plan.n_full);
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
