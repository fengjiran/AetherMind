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
///   Shared L3 helpers: AccumulateF32PanelNx16Avx2 (greedy 6/4/3/2/1 row decomposition
///      over the Nx16 tiles) and RunF32MacroPanelDriverAvx2 (five-layer
///      Nc -> Kc -> Mc -> Nr -> Mr loops) serve both RHS-contiguity branches.
///   L2 primitives: single-tile intrinsics; no Status, allocation or fallback.
///   L1 policy: SelectF32RhsContiguityAvx2, PlanF32KContigAvx2 and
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
#include <cstring>
#include <immintrin.h>

namespace aethermind::cpu::detail {
namespace {

static_assert(kF32Avx2NBlock == kGemmAvx2NR);
static_assert(kF32Avx2TinyMNBlock % 8 == 0);

// NOLINTBEGIN(portability-simd-intrinsics)

// ---- Shared L3 helpers ----------------------------------------------------
// Used by both RHS-contiguity branches. AccumulateF32PanelNx16Avx2 is the Mr layer of
// the blocking model: it splits a row block into 6/4/3/2/1 Nx16 tiles, so its
// loop lives with the tile dispatch instead of in every driver.
// RunF32MacroPanelDriverAvx2 owns the remaining Nc -> Kc -> Mc -> Nr loops.

template<int KUnroll6, int KUnroll4And3, int64_t FixedRhsKStride = 0>
AM_ALWAYS_INLINE void AccumulateF32PanelNx16Avx2(const float* lhs,
                                                 const float* rhs,
                                                 float* output,
                                                 int64_t lhs_m_stride,
                                                 int64_t rhs_k_stride,
                                                 int64_t output_m_stride,
                                                 int64_t mc,
                                                 int64_t kc,
                                                 bool accumulate) noexcept {
    for (int64_t row = 0; row < mc;) {
        const float* const a_row = lhs + row * lhs_m_stride;
        float* const c_row = output + row * output_m_stride;
        const int64_t remaining = mc - row;
        auto run_tile = [&]<int Rows, int KUnroll = 4>() noexcept {
            AccumulateF32TileNx16Avx2<Rows, KUnroll, FixedRhsKStride>(
                    a_row, rhs, c_row, lhs_m_stride, rhs_k_stride,
                    output_m_stride, kc, accumulate);
            row += Rows;
        };

        if (remaining >= kGemmAvx2MR6) {
            run_tile.template operator()<kGemmAvx2MR6, KUnroll6>();
        } else if (remaining >= 4) {
            run_tile.template operator()<4, KUnroll4And3>();
        } else if (remaining >= 3) {
            run_tile.template operator()<3, KUnroll4And3>();
        } else if (remaining >= 2) {
            run_tile.template operator()<2>();
        } else {
            run_tile.template operator()<1>();
        }
    }
}

// Offset of the first element of micro-panel `panel` inside a temporary macro
// panel that stores kc K rows of kGemmAvx2NR columns per micro-panel.
constexpr int64_t MicroPanelOffset(int64_t panel, int64_t kc) noexcept {
    return panel * kc * kGemmAvx2NR;
}

// N-contiguous packed macro-panel helper; defined in the N-contiguous branch.
void PackBPanelAvx2(const float* rhs,
                    int64_t rhs_k_stride,
                    int64_t kc,
                    int64_t nc,
                    float* packed_b) noexcept;

enum class MacroPanelBStrategy {
    kTransKContig,
    kPackNContig,
    kRawNContig
};

// Prepare one (Nc, Kc) panel in the caller's buffer or borrow the raw B slice.
template<MacroPanelBStrategy Strategy>
AM_ALWAYS_INLINE const float* PrepareBMacroPanelAvx2(const GemmArgs& args,
                                                     int64_t nb,
                                                     int64_t kb,
                                                     int64_t nc,
                                                     int64_t kc,
                                                     float* packed_b) noexcept {
    if constexpr (Strategy == MacroPanelBStrategy::kTransKContig) {
        const size_t row_bytes = static_cast<size_t>(args.b_n_stride) * sizeof(float);
        const auto* const first_row = args.b + (nb * args.b_n_stride + kb) * sizeof(float);
        const int64_t panels = nc / kGemmAvx2NR;
        for (int64_t panel = 0; panel < panels; ++panel) {
            const auto* const src = first_row + panel * kGemmAvx2NR * row_bytes;
            BuildGemmBKMajorAvx2<F32GemmBOperandOps, false>(
                    src, row_bytes, kc, packed_b + MicroPanelOffset(panel, kc));
        }
        return packed_b;
    } else {
        const auto* const src =
                reinterpret_cast<const float*>(args.b) + kb * args.b_k_stride + nb;
        if constexpr (Strategy == MacroPanelBStrategy::kPackNContig) {
            PackBPanelAvx2(src, args.b_k_stride, kc, nc, packed_b);
            return packed_b;
        } else {
            static_assert(Strategy == MacroPanelBStrategy::kRawNContig);
            return src;
        }
    }
}

struct MacroPanelConfig {
    MacroPanelBStrategy b_strategy;
    int64_t nc;
    int64_t kc;
    int64_t mc;
    int unroll6;
    int unroll4_and3;
};

// Finish a C column block across K before advancing N. The buffered sources
// build each B macro panel once before Mc so every row block reuses its
// 16-column micro-panels; the raw source reads the N-contiguous B rows in place.
template<MacroPanelConfig Config>
AM_NOINLINE void RunF32MacroPanelDriverAvx2(const GemmArgs& args, int64_t n_full) noexcept {
    AM_DCHECK(n_full >= 0 && n_full <= args.n && n_full % kGemmAvx2NR == 0);
    static_assert(Config.nc % kGemmAvx2NR == 0 && Config.mc % kGemmAvx2MR6 == 0);
    constexpr bool b_buffered = Config.b_strategy != MacroPanelBStrategy::kRawNContig;
    constexpr int64_t kFixedRhsKStride = b_buffered ? kGemmAvx2NR : 0;

    const auto* const lhs = reinterpret_cast<const float*>(args.a);
    auto* const output = reinterpret_cast<float*>(args.c);
    const auto lhs_m_stride = args.a_m_stride;
    const auto output_m_stride = args.c_m_stride;
    const auto rhs_k_stride = b_buffered ? kGemmAvx2NR : args.b_k_stride;
    alignas(64) float packed_b[b_buffered ? Config.nc * Config.kc : 1];

    // Blocking layers: Nc(nb) -> Kc(kb) -> Mc(mb) -> Nr(cb) -> Mr(AccumulateF32PanelNx16Avx2).
    for (int64_t nb = 0; nb < n_full; nb += Config.nc) {
        const int64_t nc = std::min(Config.nc, n_full - nb);
        for (int64_t kb = 0; kb < args.k; kb += Config.kc) {
            const int64_t kc = std::min(Config.kc, args.k - kb);
            const bool accumulate = kb != 0;
            const float* const b_panel = PrepareBMacroPanelAvx2<Config.b_strategy>(
                    args, nb, kb, nc, kc, packed_b);

            for (int64_t mb = 0; mb < args.m; mb += Config.mc) {
                const int64_t mc = std::min(Config.mc, args.m - mb);
                const float* const a_block = lhs + mb * lhs_m_stride + kb;
                float* const c_block = output + mb * output_m_stride + nb;
                for (int64_t cb = 0; cb < nc; cb += kGemmAvx2NR) {
                    const float* const b_block =
                            b_buffered ? b_panel + MicroPanelOffset(cb / kGemmAvx2NR, kc)
                                       : b_panel + cb;
                    AccumulateF32PanelNx16Avx2<Config.unroll6, Config.unroll4_and3, kFixedRhsKStride>(
                            a_block,
                            b_block,
                            c_block + cb,
                            lhs_m_stride,
                            rhs_k_stride,
                            output_m_stride,
                            mc,
                            kc,
                            accumulate);
                }
            }
        }
    }
}

// ---- K-contiguous branch --------------------------------------------------

constexpr int64_t kAvx2RowMR = 3;
constexpr int64_t kKContigPackBMacroPanelNC = 64;
constexpr int64_t kKContigPackBMacroPanelMC = 96;

constexpr MacroPanelConfig kTransKContigMacroConfig{
        .b_strategy = MacroPanelBStrategy::kTransKContig,
        .nc = kKContigPackBMacroPanelNC,
        .kc = kGemmAvx2PanelKC,
        .mc = kKContigPackBMacroPanelMC,
        .unroll6 = 1,
        .unroll4_and3 = 4};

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
        RunF32KContigRowBlockAvx2<kAvx2RowMR>(lhs + row * lhs_m_stride,
                                              rhs,
                                              output + row * output_m_stride,
                                              lhs_m_stride,
                                              rhs_n_stride,
                                              output_m_stride,
                                              args.k,
                                              nc);
    }

    if (row + 2 <= args.m) {
        RunF32KContigRowBlockAvx2<2>(lhs + row * lhs_m_stride,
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
        RunF32KContigRowBlockAvx2<1>(lhs + row * lhs_m_stride,
                                     rhs,
                                     output + row * output_m_stride,
                                     lhs_m_stride,
                                     rhs_n_stride,
                                     output_m_stride,
                                     args.k,
                                     nc);
    }
}

// Covers all m rows of one K panel over a raw K-contiguous B slice.
template<bool Accumulate>
void RunKContigRawRowsSliceAvx2(const float* lhs,
                                const float* rhs,
                                float* out,
                                int64_t m,
                                int64_t lhs_m_stride,
                                int64_t rhs_n_stride,
                                int64_t output_m_stride,
                                int64_t k,
                                int64_t nc) noexcept {
    int64_t row = 0;
    for (; row + kAvx2RowMR <= m; row += kAvx2RowMR) {
        RunF32KContigRowBlockAvx2<kAvx2RowMR, Accumulate>(lhs + row * lhs_m_stride,
                                                          rhs,
                                                          out + row * output_m_stride,
                                                          lhs_m_stride,
                                                          rhs_n_stride,
                                                          output_m_stride,
                                                          k,
                                                          nc);
    }

    if (row + 2 <= m) {
        RunF32KContigRowBlockAvx2<2, Accumulate>(lhs + row * lhs_m_stride,
                                                 rhs,
                                                 out + row * output_m_stride,
                                                 lhs_m_stride,
                                                 rhs_n_stride,
                                                 output_m_stride,
                                                 k,
                                                 nc);
        row += 2;
    }

    if (row < m) {
        RunF32KContigRowBlockAvx2<1, Accumulate>(lhs + row * lhs_m_stride,
                                                 rhs,
                                                 out + row * output_m_stride,
                                                 lhs_m_stride,
                                                 rhs_n_stride,
                                                 output_m_stride,
                                                 k,
                                                 nc);
    }
}

// Bounds the tail B footprint by keeping its K panel cache-resident across row
// blocks instead of re-scanning all tail rows for every 3-row block.
void RunKContigRawRowsPanelizedAvx2(const GemmArgs& args, int64_t nb, int64_t nc) noexcept {
    AM_DCHECK(nb >= 0 && nc > 0 && nb + nc <= args.n);
    const auto* const lhs_data = reinterpret_cast<const float*>(args.a);
    const auto* const rhs_data = reinterpret_cast<const float*>(args.b);
    auto* const out_data = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_n_stride = args.b_n_stride;
    const int64_t output_m_stride = args.c_m_stride;
    const auto* const rhs = rhs_data + nb * rhs_n_stride;
    auto* const output = out_data + nb;
    for (int64_t kb = 0; kb < args.k; kb += kGemmAvx2PanelKC) {
        const int64_t kc = std::min(kGemmAvx2PanelKC, args.k - kb);
        const float* const lhs = lhs_data + kb;
        const float* const rhs_panel = rhs + kb;
        if (kb == 0) {
            RunKContigRawRowsSliceAvx2<false>(lhs,
                                              rhs_panel,
                                              output,
                                              args.m,
                                              lhs_m_stride,
                                              rhs_n_stride,
                                              output_m_stride,
                                              kc,
                                              nc);
        } else {
            RunKContigRawRowsSliceAvx2<true>(lhs,
                                             rhs_panel,
                                             output,
                                             args.m,
                                             lhs_m_stride,
                                             rhs_n_stride,
                                             output_m_stride,
                                             kc,
                                             nc);
        }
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
            AccumulateF32PanelNx16Avx2<1, 4, kGemmAvx2NR>(lhs + kb,
                                                          buf_b,
                                                          output + nb,
                                                          lhs_m_stride,
                                                          kGemmAvx2NR,
                                                          output_m_stride,
                                                          args.m,
                                                          kc,
                                                          accumulate);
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
            RunF32MacroPanelDriverAvx2<kTransKContigMacroConfig>(args, plan.n_full);
            break;
    }

    if (plan.n_full < args.n) {
        const int64_t tail_cols = args.n - plan.n_full;
        if (ShouldPanelizeF32KContigTail(tail_cols, args.k)) {
            RunKContigRawRowsPanelizedAvx2(args, plan.n_full, tail_cols);
        } else {
            RunKContigRawRowsAvx2(args, plan.n_full, tail_cols);
        }
    }
}

// ---- N-contiguous branch --------------------------------------------------

constexpr int64_t kNContigTinyMKC = 64;

constexpr MacroPanelConfig kPackNContigMacroConfig{
        .b_strategy = MacroPanelBStrategy::kPackNContig,
        .nc = kGemmAvx2NContigNC,
        .kc = kGemmAvx2NContigKC,
        .mc = kGemmAvx2NContigMC,
        .unroll6 = 2,
        .unroll4_and3 = 2};
constexpr MacroPanelConfig kRawNContigMacroConfig{
        .b_strategy = MacroPanelBStrategy::kRawNContig,
        .nc = kGemmAvx2NContigNC,
        .kc = kGemmAvx2NContigKC,
        .mc = kGemmAvx2NContigMC,
        .unroll6 = 2,
        .unroll4_and3 = 2};

// Store each 16-column block as consecutive 16-float rows in K order.
void PackBPanelAvx2(const float* rhs,
                    int64_t rhs_k_stride,
                    int64_t kc,
                    int64_t nc,
                    float* packed_b) noexcept {
    for (int64_t k = 0; k < kc; ++k) {
        const float* const row = rhs + k * rhs_k_stride;
        for (int64_t cb = 0; cb < nc; cb += kGemmAvx2NR) {
            std::memcpy(packed_b + MicroPanelOffset(cb / kGemmAvx2NR, kc) + k * kGemmAvx2NR,
                        row + cb,
                        kGemmAvx2NR * sizeof(float));
        }
    }
}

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
                RunF32MacroPanelDriverAvx2<kPackNContigMacroConfig>(args, plan.n_full);
            } else {
                RunF32MacroPanelDriverAvx2<kRawNContigMacroConfig>(args, plan.n_full);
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
void RunGemmA32B32RhsKContigAvx2(const GemmArgs& args) noexcept {
    AM_DCHECK(args.m > 0 && args.n > 0 && args.k > 0);
    AM_DCHECK(args.a_k_stride == 1 && args.b_k_stride == 1 && args.c_n_stride == 1);
    RunKContigPlanAvx2(args, PlanF32KContigAvx2(args));
}

void RunGemmA32B32RhsNContigAvx2(const GemmArgs& args) noexcept {
    AM_DCHECK(args.m > 0 && args.n > 0 && args.k > 0);
    AM_DCHECK(args.a_k_stride == 1 && args.b_n_stride == 1 && args.c_n_stride == 1);
    RunNContigPlanAvx2(args, PlanF32NContigAvx2(args));
}
#endif

} // namespace aethermind::cpu::detail
