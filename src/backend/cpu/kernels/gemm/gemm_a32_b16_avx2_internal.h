#ifndef AETHERMIND_BACKEND_CPU_KERNELS_GEMM_GEMM_A32_B16_AVX2_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_GEMM_GEMM_A32_B16_AVX2_INTERNAL_H

/// @file gemm_a32_b16_avx2_internal.h
/// @brief AVX2 F32 A operand x 16-bit B operand GEMM kernels.
///
/// Only translation units compiled with AVX2 and FMA enabled (`-mavx2 -mfma`)
/// may include this header: it pulls in intrinsics-based inline definitions
/// from the shared AVX2 headers, and the F16 B-operand specialization also
/// requires F16C.

#include "aethermind/backend/cpu/kernels/common/simd_utils.h"
#include "gemm_avx2_internal.h"
#include "gemm_b16_avx2_internal.h"
#include "gemm_internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace aethermind::cpu::detail {

template<typename BOperandOps, int Rows, int Cols>
bool TryGemmB16DotTile(const GemmArgs& args, int64_t row, int64_t col,
                       float input_magnitude) noexcept {
    const auto* input = reinterpret_cast<const float*>(args.a);
    auto* output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_n_stride = args.b_n_stride;
    const int64_t output_m_stride = args.c_m_stride;
    __m256 acc[Rows][Cols];
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) {
            acc[r][c] = _mm256_setzero_ps();
        }
    }

    // A single output row leaves registers for independent magnitude chains.
    // The 2-row tile uses its remaining registers for the extra FMA sums.
    constexpr int kMagnitudeChains = Rows == 1 ? Cols : 1;
    __m256 rhs_magnitude[kMagnitudeChains]{};
    const __m256 sign = _mm256_set1_ps(-0.0f);
    int64_t k = 0;
    for (; k + 8 <= args.k; k += 8) {
        __m256 inputs[Rows];
        for (int r = 0; r < Rows; ++r) {
            inputs[r] = _mm256_loadu_ps(input + (row + r) * lhs_m_stride + k);
        }

        for (int c = 0; c < Cols; ++c) {
            const __m256 rhss = BOperandOps::LoadEight(
                    args.b + ((col + c) * rhs_n_stride + k) * sizeof(uint16_t));
            __m256& magnitude = rhs_magnitude[c % kMagnitudeChains];
            magnitude = _mm256_max_ps(magnitude, _mm256_andnot_ps(sign, rhss));
            for (int r = 0; r < Rows; ++r) {
                acc[r][c] = _mm256_fmadd_ps(inputs[r], rhss, acc[r][c]);
            }
        }
    }

    __m256 reduced_magnitude = rhs_magnitude[0];
    for (int c = 1; c < kMagnitudeChains; ++c) {
        reduced_magnitude = _mm256_max_ps(reduced_magnitude, rhs_magnitude[c]);
    }

    alignas(32) float magnitudes[8];
    _mm256_store_ps(magnitudes, reduced_magnitude);
    float max_rhs = 0.0f;
    for (const float value: magnitudes) {
        max_rhs = std::max(max_rhs, value);
    }

    float results[Rows][Cols];
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) {
            results[r][c] = HorizontalSumAvx2(acc[r][c]);
        }
    }

    for (; k < args.k; ++k) {
        for (int c = 0; c < Cols; ++c) {
            const float rhs = BOperandOps::LoadOne(
                    args.b + ((col + c) * rhs_n_stride + k) * sizeof(uint16_t));
            max_rhs = std::max(max_rhs, std::fabs(rhs));
            for (int r = 0; r < Rows; ++r) {
                results[r][c] += input[(row + r) * lhs_m_stride + k] * rhs;
            }
        }
    }

    if (!GemmReductionMagnitudeIsSafe(input_magnitude, max_rhs, args.k)) {
        return false;
    }

    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) {
            if (!std::isfinite(results[r][c])) {
                return false;
            }
            output[(row + r) * output_m_stride + col + c] = results[r][c];
        }
    }
    return true;
}

template<typename BOperandOps, int Rows>
bool TryGemmB16Rows(const GemmArgs& args, int64_t row) noexcept {
    const auto* input = reinterpret_cast<const float*>(args.a);
    const int64_t lhs_m_stride = args.a_m_stride;
    float max_input = 0.0f;
    for (int r = 0; r < Rows; ++r) {
        max_input = std::max(
                max_input,
                GemmInputMagnitude(input + (row + r) * lhs_m_stride, args.k));
    }

    int64_t col = 0;
    for (; col + 4 <= args.n; col += 4) {
        if (!TryGemmB16DotTile<BOperandOps, Rows, 4>(args, row, col, max_input)) {
            return false;
        }
    }

    for (; col < args.n; ++col) {
        if (!TryGemmB16DotTile<BOperandOps, Rows, 1>(args, row, col, max_input)) {
            return false;
        }
    }
    return true;
}

template<typename BOperandOps>
bool TryGemmB16Direct(const GemmArgs& args) noexcept {
    int64_t row = 0;
    for (; row + 2 <= args.m; row += 2) {
        if (!TryGemmB16Rows<BOperandOps, 2>(args, row)) {
            return false;
        }
    }
    return row == args.m || TryGemmB16Rows<BOperandOps, 1>(args, row);
}

template<typename BOperandOps, bool PackA>
bool TryGemmB16FullTiles(const GemmArgs& args, int64_t m_full, int64_t n_full) noexcept {
    const auto* input = reinterpret_cast<const float*>(args.a);
    auto* output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_n_stride = args.b_n_stride;
    const int64_t output_m_stride = args.c_m_stride;

    // Reuse each B panel across a larger M block. Cap the logical direct A
    // footprint at 512 KiB per K panel to limit repeated reads and page walks;
    // 252 is the largest multiple of the 6-row tile below that cap.
    constexpr int64_t kDirectRows = 252;
    static_assert(kDirectRows % kGemmAvx2MR6 == 0);
    const int64_t row_block = PackA ? kGemmAvx2MB : kDirectRows;
    const int64_t a_stride = PackA ? kGemmAvx2PanelKC : lhs_m_stride;
    alignas(32) float panel_a[PackA ? kGemmAvx2MB * kGemmAvx2PanelKC : 1];
    alignas(32) float panel_b[kGemmAvx2PanelKC * kGemmAvx2NR];
    const size_t rhs_row_bytes = static_cast<size_t>(rhs_n_stride) * sizeof(uint16_t);
    for (int64_t kb = 0; kb < args.k; kb += kGemmAvx2PanelKC) {
        const int64_t kc = std::min(kGemmAvx2PanelKC, args.k - kb);
        for (int64_t mb = 0; mb < m_full; mb += row_block) {
            // Both row_block candidates are even and m_full is rounded to an
            // even count, so every block decomposes into whole 6/4/2-row tiles.
            const int64_t rows = std::min(row_block, m_full - mb);
            const float* src_a = input + mb * lhs_m_stride + kb;
            float max_a = 0.0f;
            for (int64_t row = 0; row < rows; ++row) {
                const float* src = src_a + row * lhs_m_stride;
                if constexpr (PackA) {
                    std::copy_n(src, kc, panel_a + row * kGemmAvx2PanelKC);
                }
                max_a = std::max(max_a, GemmInputMagnitude(src, kc));
            }

            const float* a = PackA ? panel_a : src_a;
            for (int64_t nb = 0; nb < n_full; nb += kGemmAvx2NR) {
                const auto* src = args.b + (nb * rhs_n_stride + kb) * sizeof(uint16_t);
                if (const float max_b = BuildGemmB16KMajorAvx2<BOperandOps>(
                            src, rhs_row_bytes, kc, panel_b);
                    !GemmReductionMagnitudeIsSafe(max_a, max_b, args.k)) {
                    return false;
                }

                for (int64_t row = 0; row < rows;) {
                    const int64_t remaining = rows - row;
                    const float* a_row = a + row * a_stride;
                    float* const out_row = output + (mb + row) * output_m_stride + nb;
                    if (remaining >= kGemmAvx2MR6) {
                        AccumulateF32TileNx16Avx2<6, 2, kGemmAvx2NR>(a_row, panel_b, out_row, a_stride,
                                                                     kGemmAvx2NR, output_m_stride, kc);
                        row += kGemmAvx2MR6;
                    } else if (remaining >= 4) {
                        AccumulateF32TileNx16Avx2<4, 4, kGemmAvx2NR>(a_row, panel_b, out_row, a_stride,
                                                                     kGemmAvx2NR, output_m_stride, kc);
                        row += 4;
                    } else {
                        AccumulateF32TileNx16Avx2<2, 4, kGemmAvx2NR>(a_row, panel_b, out_row, a_stride,
                                                                     kGemmAvx2NR, output_m_stride, kc);
                        row += 2;
                    }
                }
            }
        }
    }
    return true;
}

template<typename BOperandOps>
bool TryGemmB16Blocked(const GemmArgs& args) noexcept {
    const auto* input = reinterpret_cast<const float*>(args.a);
    auto* output = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t rhs_n_stride = args.b_n_stride;
    const int64_t output_m_stride = args.c_m_stride;
    // Even row count so the 6/4/2-row tile decomposition covers every blocked
    // row; at most one odd row remains for the direct M-tail path.
    const int64_t m_full = args.m - args.m % 2;
    const int64_t n_full = args.n - args.n % kGemmAvx2NR;
    if (n_full == 0) {
        return TryGemmB16Direct<BOperandOps>(args);
    }

    for (int64_t row = 0; row < m_full; ++row) {
        std::fill_n(output + row * output_m_stride, n_full, 0.0f);
    }

    // A short K, such as the narrow-K LM head in the model fixture, has little
    // B-packing cost and benefits from the smaller C working set of packed A.
    const bool reuse_b = m_full > kGemmAvx2MB && args.k >= kGemmAvx2PanelKC;
    const bool computed = reuse_b
                                  ? TryGemmB16FullTiles<BOperandOps, false>(args, m_full, n_full)
                                  : TryGemmB16FullTiles<BOperandOps, true>(args, m_full, n_full);
    if (!computed) {
        return false;
    }

    for (int64_t row = 0; row < m_full; ++row) {
        for (int64_t col = 0; col < n_full; ++col) {
            if (!std::isfinite(output[row * output_m_stride + col])) {
                return false;
            }
        }
    }

    if (n_full < args.n) {
        GemmArgs edge = args;
        edge.m = m_full;
        edge.n -= n_full;
        edge.b += (n_full * rhs_n_stride) * sizeof(uint16_t);
        edge.c = reinterpret_cast<std::byte*>(output + n_full);
        if (!TryGemmB16Direct<BOperandOps>(edge)) {
            return false;
        }
    }

    if (m_full < args.m) {
        GemmArgs edge = args;
        edge.m -= m_full;
        edge.a = reinterpret_cast<const std::byte*>(input + m_full * lhs_m_stride);
        edge.c = reinterpret_cast<std::byte*>(output + m_full * output_m_stride);
        if (!TryGemmB16Direct<BOperandOps>(edge)) {
            return false;
        }
    }
    return true;
}

template<typename BOperandOps>
bool TryGemmA32B16Avx2Fma(const GemmArgs& args) noexcept {
    if (args.m == 0 || args.n == 0 || args.k == 0 ||
        args.a_k_stride != 1 || args.b_k_stride != 1 || args.c_n_stride != 1) {
        return false;
    }
    return args.m <= 8 ? TryGemmB16Direct<BOperandOps>(args) : TryGemmB16Blocked<BOperandOps>(args);
}

} // namespace aethermind::cpu::detail
#endif
