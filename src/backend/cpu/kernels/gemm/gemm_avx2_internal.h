#ifndef AETHERMIND_BACKEND_CPU_KERNELS_GEMM_GEMM_AVX2_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_GEMM_GEMM_AVX2_INTERNAL_H

/// @file gemm_avx2_internal.h
/// @brief Shared dtype-agnostic AVX2 GEMM constants, B-operand adapters, k-major
///        B block construction and F32 tile kernels.
///
/// Only translation units compiled with AVX2 and FMA enabled (`-mavx2 -mfma`)
/// may include this header: it exposes `<immintrin.h>` types and intrinsics
/// whose inline definitions are compiled into every consuming TU.

#include "aethermind/backend/cpu/kernels/common/simd_utils.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace aethermind::cpu::detail {

inline constexpr int64_t kGemmAvx2PanelKC = 512;
inline constexpr int64_t kGemmAvx2NContigKC = 128;
inline constexpr int64_t kGemmAvx2NContigNC = 128;
inline constexpr int64_t kGemmAvx2NContigMC = 96;
inline constexpr int64_t kGemmAvx2NR = 16;
inline constexpr int64_t kGemmAvx2MR6 = 6;
inline constexpr int64_t kGemmAvx2MB = 48;

/// @brief B-operand adapter for plain F32 rows consumed by BuildGemmBKMajorAvx2.
struct F32GemmBOperandOps {
    static constexpr size_t kElementBytes = sizeof(float);

    static __m256 LoadEight(const std::byte* data) noexcept {
        return _mm256_loadu_ps(reinterpret_cast<const float*>(data));
    }

    static float LoadOne(const std::byte* data) noexcept {
        float value;
        std::memcpy(&value, data, sizeof(value));
        return value;
    }
};

// NOLINTBEGIN(portability-simd-intrinsics)
// This microkernel is intentionally AVX2-specific; per-ISA kernels are the
// backend's design, so the portability check does not apply.
// A source row holds eight consecutive K values from one B row. Write
// each transposed row to eight adjacent N lanes of the F32 compute block.
inline void TransposeGemmBBlock8x8Avx2(const __m256 (&rows)[8], float* out) noexcept {
    const __m256 pair01_lo = _mm256_unpacklo_ps(rows[0], rows[1]);
    const __m256 pair01_hi = _mm256_unpackhi_ps(rows[0], rows[1]);
    const __m256 pair23_lo = _mm256_unpacklo_ps(rows[2], rows[3]);
    const __m256 pair23_hi = _mm256_unpackhi_ps(rows[2], rows[3]);
    const __m256 pair45_lo = _mm256_unpacklo_ps(rows[4], rows[5]);
    const __m256 pair45_hi = _mm256_unpackhi_ps(rows[4], rows[5]);
    const __m256 pair67_lo = _mm256_unpacklo_ps(rows[6], rows[7]);
    const __m256 pair67_hi = _mm256_unpackhi_ps(rows[6], rows[7]);

    const __m256 first4[4]{
            _mm256_shuffle_ps(pair01_lo, pair23_lo, 0x44),
            _mm256_shuffle_ps(pair01_lo, pair23_lo, 0xee),
            _mm256_shuffle_ps(pair01_hi, pair23_hi, 0x44),
            _mm256_shuffle_ps(pair01_hi, pair23_hi, 0xee)};
    const __m256 last4[4]{
            _mm256_shuffle_ps(pair45_lo, pair67_lo, 0x44),
            _mm256_shuffle_ps(pair45_lo, pair67_lo, 0xee),
            _mm256_shuffle_ps(pair45_hi, pair67_hi, 0x44),
            _mm256_shuffle_ps(pair45_hi, pair67_hi, 0xee)};
    for (int i = 0; i < 4; ++i) {
        _mm256_store_ps(out + i * kGemmAvx2NR, _mm256_permute2f128_ps(first4[i], last4[i], 0x20));
        _mm256_store_ps(out + (i + 4) * kGemmAvx2NR, _mm256_permute2f128_ps(first4[i], last4[i], 0x31));
    }
}

// Builds an NR-column k-major block (row stride in bytes) from full B rows for
// the F32 tile kernels: full 8x8 K blocks are transposed with
// TransposeGemmBBlock8x8Avx2, the K remainder is scalar. With TrackMagnitude the
// largest finite |B element| is returned; otherwise the return value is 0.
template<class BOperandOps, bool TrackMagnitude>
float BuildGemmBKMajorAvx2(const std::byte* rhs, size_t row_bytes,
                           int64_t kc, float* block) noexcept {
    static_assert(kGemmAvx2NR % 8 == 0);
    __m256 max_vector = _mm256_setzero_ps();
    float max_tail = 0.0f;
    // Load eight B rows at a time to limit active source lines when
    // power-of-two row strides map the rows to the same L1 cache sets.
    for (int64_t col = 0; col < kGemmAvx2NR; col += 8) {
        const auto* stripe = rhs + col * row_bytes;
        int64_t k = 0;
        for (; k + 8 <= kc; k += 8) {
            const auto* src = stripe + k * BOperandOps::kElementBytes;
            __m256 rows[8];
            for (size_t lane = 0; lane < 8; ++lane) {
                rows[lane] = BOperandOps::LoadEight(src + lane * row_bytes);
                if constexpr (TrackMagnitude) {
                    const __m256 magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), rows[lane]);
                    // Keep the finite maximum even when a B element is NaN. The
                    // caller detects non-finite results and recomputes the output.
                    max_vector = _mm256_max_ps(magnitude, max_vector);
                }
            }
            TransposeGemmBBlock8x8Avx2(rows, block + k * kGemmAvx2NR + col);
        }

        for (; k < kc; ++k) {
            const auto* src = stripe + k * BOperandOps::kElementBytes;
            for (size_t lane = 0; lane < 8; ++lane) {
                const float value = BOperandOps::LoadOne(src + lane * row_bytes);
                block[k * kGemmAvx2NR + col + lane] = value;
                if constexpr (TrackMagnitude) {
                    max_tail = std::max(max_tail, std::fabs(value));
                }
            }
        }
    }

    if constexpr (TrackMagnitude) {
        alignas(32) float magnitudes[8];
        _mm256_store_ps(magnitudes, max_vector);
        for (const float value: magnitudes) {
            max_tail = std::max(max_tail, value);
        }
    }
    return max_tail;
}

// Overwrites one Rows x 4 K-contiguous tile.
template<int Rows>
void ComputeF32KContigTileNx4Avx2(const float* lhs, int64_t lhs_m_stride,
                                  const float* rhs, int64_t rhs_n_stride,
                                  int64_t k, float* out,
                                  int64_t out_m_stride) noexcept {
    static_assert(Rows >= 1 && Rows <= 3);
    const float* const l0 = lhs;
    const float* l1 = nullptr;
    const float* l2 = nullptr;
    if constexpr (Rows >= 2) {
        l1 = l0 + lhs_m_stride;
    }

    if constexpr (Rows >= 3) {
        l2 = l1 + lhs_m_stride;
    }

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
    if constexpr (Rows == 1) {
        // Two independent chains per output cover the two K8 steps.
        __m256 second0 = _mm256_setzero_ps();
        __m256 second1 = _mm256_setzero_ps();
        __m256 second2 = _mm256_setzero_ps();
        __m256 second3 = _mm256_setzero_ps();
        for (; inner + 16 <= k; inner += 16) {
            const __m256 a0 = _mm256_loadu_ps(l0 + inner);
            const __m256 a1 = _mm256_loadu_ps(l0 + inner + 8);
            s00 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(r0 + inner), s00);
            second0 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(r0 + inner + 8), second0);
            s01 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(r1 + inner), s01);
            second1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(r1 + inner + 8), second1);
            s02 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(r2 + inner), s02);
            second2 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(r2 + inner + 8), second2);
            s03 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(r3 + inner), s03);
            second3 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(r3 + inner + 8), second3);
        }

        if (inner + 8 <= k) {
            const __m256 a0 = _mm256_loadu_ps(l0 + inner);
            s00 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(r0 + inner), s00);
            s01 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(r1 + inner), s01);
            s02 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(r2 + inner), s02);
            s03 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(r3 + inner), s03);
            inner += 8;
        }
        s00 = _mm256_add_ps(s00, second0);
        s01 = _mm256_add_ps(s01, second1);
        s02 = _mm256_add_ps(s02, second2);
        s03 = _mm256_add_ps(s03, second3);
    } else {
        // At three rows, 12 accumulators and 3 A vectors leave one B temporary.
        for (; inner + 8 <= k; inner += 8) {
            const __m256 a0 = _mm256_loadu_ps(l0 + inner);
            const __m256 a1 = _mm256_loadu_ps(l1 + inner);
            __m256 a2 = _mm256_setzero_ps();
            if constexpr (Rows == 3) {
                a2 = _mm256_loadu_ps(l2 + inner);
            }

            const __m256 b0 = _mm256_loadu_ps(r0 + inner);
            s00 = _mm256_fmadd_ps(a0, b0, s00);
            s10 = _mm256_fmadd_ps(a1, b0, s10);
            if constexpr (Rows == 3) {
                s20 = _mm256_fmadd_ps(a2, b0, s20);
            }

            const __m256 b1 = _mm256_loadu_ps(r1 + inner);
            s01 = _mm256_fmadd_ps(a0, b1, s01);
            s11 = _mm256_fmadd_ps(a1, b1, s11);
            if constexpr (Rows == 3) {
                s21 = _mm256_fmadd_ps(a2, b1, s21);
            }

            const __m256 b2 = _mm256_loadu_ps(r2 + inner);
            s02 = _mm256_fmadd_ps(a0, b2, s02);
            s12 = _mm256_fmadd_ps(a1, b2, s12);
            if constexpr (Rows == 3) {
                s22 = _mm256_fmadd_ps(a2, b2, s22);
            }

            const __m256 b3 = _mm256_loadu_ps(r3 + inner);
            s03 = _mm256_fmadd_ps(a0, b3, s03);
            s13 = _mm256_fmadd_ps(a1, b3, s13);
            if constexpr (Rows == 3) {
                s23 = _mm256_fmadd_ps(a2, b3, s23);
            }
        }
    }

    float o00 = HorizontalSumAvx2(s00);
    float o01 = HorizontalSumAvx2(s01);
    float o02 = HorizontalSumAvx2(s02);
    float o03 = HorizontalSumAvx2(s03);
    float o10 = 0.0f;
    float o11 = 0.0f;
    float o12 = 0.0f;
    float o13 = 0.0f;
    float o20 = 0.0f;
    float o21 = 0.0f;
    float o22 = 0.0f;
    float o23 = 0.0f;
    if constexpr (Rows >= 2) {
        o10 = HorizontalSumAvx2(s10);
        o11 = HorizontalSumAvx2(s11);
        o12 = HorizontalSumAvx2(s12);
        o13 = HorizontalSumAvx2(s13);
    }

    if constexpr (Rows >= 3) {
        o20 = HorizontalSumAvx2(s20);
        o21 = HorizontalSumAvx2(s21);
        o22 = HorizontalSumAvx2(s22);
        o23 = HorizontalSumAvx2(s23);
    }

    for (; inner < k; ++inner) {
        const float x0 = l0[inner];
        const float y0 = r0[inner];
        const float y1 = r1[inner];
        const float y2 = r2[inner];
        const float y3 = r3[inner];
        o00 += x0 * y0;
        o01 += x0 * y1;
        o02 += x0 * y2;
        o03 += x0 * y3;
        if constexpr (Rows >= 2) {
            const float x1 = l1[inner];
            o10 += x1 * y0;
            o11 += x1 * y1;
            o12 += x1 * y2;
            o13 += x1 * y3;
        }

        if constexpr (Rows >= 3) {
            const float x2 = l2[inner];
            o20 += x2 * y0;
            o21 += x2 * y1;
            o22 += x2 * y2;
            o23 += x2 * y3;
        }
    }

    out[0] = o00;
    out[1] = o01;
    out[2] = o02;
    out[3] = o03;
    if constexpr (Rows >= 2) {
        float* const out1 = out + out_m_stride;
        out1[0] = o10;
        out1[1] = o11;
        out1[2] = o12;
        out1[3] = o13;
    }

    if constexpr (Rows >= 3) {
        float* const out2 = out + 2 * out_m_stride;
        out2[0] = o20;
        out2[1] = o21;
        out2[2] = o22;
        out2[3] = o23;
    }
}

// Named accumulators let the 1/2-column tiles reduce directly from registers.
template<int Rows, int Cols>
void ComputeF32KContigRemainderTileAvx2(const float* lhs, int64_t lhs_m_stride,
                                        const float* rhs, int64_t rhs_n_stride,
                                        int64_t k, float* out,
                                        int64_t out_m_stride) noexcept {
    static_assert(Rows >= 1 && Rows <= 3);
    static_assert(Cols == 1 || Cols == 2);
    const float* const l0 = lhs;
    const float* l1 = nullptr;
    const float* l2 = nullptr;
    if constexpr (Rows >= 2) {
        l1 = l0 + lhs_m_stride;
    }

    if constexpr (Rows >= 3) {
        l2 = l1 + lhs_m_stride;
    }

    const float* const r0 = rhs;
    const float* r1 = nullptr;
    if constexpr (Cols >= 2) {
        r1 = r0 + rhs_n_stride;
    }

    __m256 s00 = _mm256_setzero_ps();
    __m256 s01 = _mm256_setzero_ps();
    __m256 s10 = _mm256_setzero_ps();
    __m256 s11 = _mm256_setzero_ps();
    __m256 s20 = _mm256_setzero_ps();
    __m256 s21 = _mm256_setzero_ps();

    int64_t inner = 0;
    if constexpr (Rows == 3) {
        for (; inner + 8 <= k; inner += 8) {
            const __m256 a0 = _mm256_loadu_ps(l0 + inner);
            const __m256 a1 = _mm256_loadu_ps(l1 + inner);
            const __m256 a2 = _mm256_loadu_ps(l2 + inner);
            const __m256 b0 = _mm256_loadu_ps(r0 + inner);

            s00 = _mm256_fmadd_ps(a0, b0, s00);
            s10 = _mm256_fmadd_ps(a1, b0, s10);
            s20 = _mm256_fmadd_ps(a2, b0, s20);

            if constexpr (Cols == 2) {
                const __m256 b1 = _mm256_loadu_ps(r1 + inner);
                s01 = _mm256_fmadd_ps(a0, b1, s01);
                s11 = _mm256_fmadd_ps(a1, b1, s11);
                s21 = _mm256_fmadd_ps(a2, b1, s21);
            }
        }
    } else {
        // Amortize the merge over at least two K16 steps.
        if (k >= 32) {
            // Two independent chains per output cover the two K8 steps.
            __m256 second00 = _mm256_setzero_ps();
            __m256 second01 = _mm256_setzero_ps();
            __m256 second10 = _mm256_setzero_ps();
            __m256 second11 = _mm256_setzero_ps();
            for (; inner + 16 <= k; inner += 16) {
                const int64_t next_inner = inner + 8;
                const __m256 a0 = _mm256_loadu_ps(l0 + inner);
                const __m256 a0_next = _mm256_loadu_ps(l0 + next_inner);
                const __m256 b0 = _mm256_loadu_ps(r0 + inner);
                const __m256 b0_next = _mm256_loadu_ps(r0 + next_inner);

                s00 = _mm256_fmadd_ps(a0, b0, s00);
                second00 = _mm256_fmadd_ps(a0_next, b0_next, second00);

                __m256 b1 = _mm256_setzero_ps();
                __m256 b1_next = _mm256_setzero_ps();
                if constexpr (Cols == 2) {
                    b1 = _mm256_loadu_ps(r1 + inner);
                    b1_next = _mm256_loadu_ps(r1 + next_inner);
                    s01 = _mm256_fmadd_ps(a0, b1, s01);
                    second01 = _mm256_fmadd_ps(a0_next, b1_next, second01);
                }

                if constexpr (Rows == 2) {
                    const __m256 a1 = _mm256_loadu_ps(l1 + inner);
                    const __m256 a1_next = _mm256_loadu_ps(l1 + next_inner);
                    s10 = _mm256_fmadd_ps(a1, b0, s10);
                    second10 = _mm256_fmadd_ps(a1_next, b0_next, second10);

                    if constexpr (Cols == 2) {
                        s11 = _mm256_fmadd_ps(a1, b1, s11);
                        second11 = _mm256_fmadd_ps(a1_next, b1_next, second11);
                    }
                }
            }

            s00 = _mm256_add_ps(s00, second00);
            if constexpr (Cols == 2) {
                s01 = _mm256_add_ps(s01, second01);
            }

            if constexpr (Rows == 2) {
                s10 = _mm256_add_ps(s10, second10);
                if constexpr (Cols == 2) {
                    s11 = _mm256_add_ps(s11, second11);
                }
            }
        }

        for (; inner + 8 <= k; inner += 8) {
            const __m256 a0 = _mm256_loadu_ps(l0 + inner);
            const __m256 b0 = _mm256_loadu_ps(r0 + inner);
            s00 = _mm256_fmadd_ps(a0, b0, s00);
            __m256 b1 = _mm256_setzero_ps();
            if constexpr (Cols == 2) {
                b1 = _mm256_loadu_ps(r1 + inner);
                s01 = _mm256_fmadd_ps(a0, b1, s01);
            }

            if constexpr (Rows == 2) {
                const __m256 a1 = _mm256_loadu_ps(l1 + inner);
                s10 = _mm256_fmadd_ps(a1, b0, s10);
                if constexpr (Cols == 2) {
                    s11 = _mm256_fmadd_ps(a1, b1, s11);
                }
            }
        }
    }

    float o00 = HorizontalSumAvx2(s00);
    float o01 = 0.0f;
    float o10 = 0.0f;
    float o11 = 0.0f;
    float o20 = 0.0f;
    float o21 = 0.0f;
    if constexpr (Cols >= 2) {
        o01 = HorizontalSumAvx2(s01);
    }

    if constexpr (Rows >= 2) {
        o10 = HorizontalSumAvx2(s10);
        if constexpr (Cols >= 2) {
            o11 = HorizontalSumAvx2(s11);
        }
    }

    if constexpr (Rows >= 3) {
        o20 = HorizontalSumAvx2(s20);
        if constexpr (Cols >= 2) {
            o21 = HorizontalSumAvx2(s21);
        }
    }

    for (; inner < k; ++inner) {
        const float a0 = l0[inner];
        const float b0 = r0[inner];
        o00 += a0 * b0;

        if constexpr (Rows == 3) {
            const float a1 = l1[inner];
            o10 += a1 * b0;
            const float a2 = l2[inner];
            o20 += a2 * b0;

            if constexpr (Cols == 2) {
                const float b1 = r1[inner];
                o01 += a0 * b1;
                o11 += a1 * b1;
                o21 += a2 * b1;
            }
        } else if constexpr (Rows == 2) {
            const float a1 = l1[inner];
            o10 += a1 * b0;

            if constexpr (Cols == 2) {
                const float b1 = r1[inner];
                o01 += a0 * b1;
                o11 += a1 * b1;
            }
        } else {
            if constexpr (Cols == 2) {
                o01 += a0 * r1[inner];
            }
        }
    }

    out[0] = o00;
    if constexpr (Cols >= 2) {
        out[1] = o01;
    }

    if constexpr (Rows >= 2) {
        float* const out1 = out + out_m_stride;
        out1[0] = o10;
        if constexpr (Cols >= 2) {
            out1[1] = o11;
        }
    }

    if constexpr (Rows >= 3) {
        float* const out2 = out + 2 * out_m_stride;
        out2[0] = o20;
        if constexpr (Cols >= 2) {
            out2[1] = o21;
        }
    }
}

// Covers a Rows x cols raw-row rectangle using full 4-column tiles and
// 2/1-column remainder kernels for the N tail.
template<int Rows>
void ComputeF32KContigBlockAvx2(const float* lhs, int64_t lhs_m_stride,
                                const float* rhs, int64_t rhs_n_stride,
                                int64_t k, int64_t cols,
                                float* out, int64_t out_m_stride) noexcept {
    static_assert(Rows >= 1 && Rows <= 3);
    int64_t col = 0;
    for (constexpr int64_t kColBlock = 4; col + kColBlock <= cols; col += kColBlock) {
        ComputeF32KContigTileNx4Avx2<Rows>(lhs,
                                           lhs_m_stride,
                                           rhs + col * rhs_n_stride,
                                           rhs_n_stride,
                                           k,
                                           out + col,
                                           out_m_stride);
    }

    if (col + 2 <= cols) {
        ComputeF32KContigRemainderTileAvx2<Rows, 2>(lhs,
                                                    lhs_m_stride,
                                                    rhs + col * rhs_n_stride,
                                                    rhs_n_stride,
                                                    k,
                                                    out + col,
                                                    out_m_stride);
        col += 2;
    }

    if (col < cols) {
        ComputeF32KContigRemainderTileAvx2<Rows, 1>(lhs,
                                                    lhs_m_stride,
                                                    rhs + col * rhs_n_stride,
                                                    rhs_n_stride,
                                                    k,
                                                    out + col,
                                                    out_m_stride);
    }
}

// Nx16 F32 accumulation tile (Rows in {1, 2, 3, 4, 6}): two independent 8-wide
// accumulator chains per row span the 16 output columns. Rows=6/4 unroll K by 2
// (blocked callers may use K1/K4) and Rows=3/2/1 use K4. A is read directly from
// strided rows via scalar broadcast; B rows are read via `_mm256_loadu_ps`
// with `rhs_k_stride` (default NR=16 for k-major blocks). `accumulate=false`
// overwrites the output tile and is used by the first K panel; later panels add
// their partial sums at store time. Explicit named accumulators keep the chains
// in YMM instead of materializing an indexed array on the stack.
template<int Rows, int KUnroll = 4>
void AccumulateF32TileNx16Avx2(const float* buf_a,
                               const float* buf_b,
                               int64_t kc_len,
                               int64_t output_m_stride,
                               float* out_row0,
                               int64_t lhs_m_stride,
                               int64_t rhs_k_stride = kGemmAvx2NR,
                               bool accumulate = true) noexcept {
    static_assert(Rows == 1 || Rows == 2 || Rows == 3 || Rows == 4 || Rows == 6);
    static_assert(KUnroll == 1 || KUnroll == 2 || KUnroll == 4);
    const float* const r0 = buf_a;
    const float* r1 = nullptr;
    const float* r2 = nullptr;
    const float* r3 = nullptr;
    const float* r4 = nullptr;
    const float* r5 = nullptr;
    if constexpr (Rows >= 2) {
        r1 = r0 + lhs_m_stride;
    }

    if constexpr (Rows >= 3) {
        r2 = r1 + lhs_m_stride;
    }

    if constexpr (Rows >= 4) {
        r3 = r2 + lhs_m_stride;
    }

    if constexpr (Rows >= 6) {
        r4 = r3 + lhs_m_stride;
        r5 = r4 + lhs_m_stride;
    }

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

    const float* b_row = buf_b;
    auto process_k = [&](int64_t inner_k) noexcept {
        const __m256 b0 = _mm256_loadu_ps(b_row);
        const __m256 b1 = _mm256_loadu_ps(b_row + 8);
        const __m256 a0 = _mm256_broadcast_ss(r0 + inner_k);
        s00 = _mm256_fmadd_ps(a0, b0, s00);
        s01 = _mm256_fmadd_ps(a0, b1, s01);
        if constexpr (Rows >= 2) {
            const __m256 a1 = _mm256_broadcast_ss(r1 + inner_k);
            s10 = _mm256_fmadd_ps(a1, b0, s10);
            s11 = _mm256_fmadd_ps(a1, b1, s11);
        }

        if constexpr (Rows >= 3) {
            const __m256 a2 = _mm256_broadcast_ss(r2 + inner_k);
            s20 = _mm256_fmadd_ps(a2, b0, s20);
            s21 = _mm256_fmadd_ps(a2, b1, s21);
        }

        if constexpr (Rows >= 4) {
            const __m256 a3 = _mm256_broadcast_ss(r3 + inner_k);
            s30 = _mm256_fmadd_ps(a3, b0, s30);
            s31 = _mm256_fmadd_ps(a3, b1, s31);
        }

        if constexpr (Rows >= 6) {
            const __m256 a4 = _mm256_broadcast_ss(r4 + inner_k);
            s40 = _mm256_fmadd_ps(a4, b0, s40);
            s41 = _mm256_fmadd_ps(a4, b1, s41);
            const __m256 a5 = _mm256_broadcast_ss(r5 + inner_k);
            s50 = _mm256_fmadd_ps(a5, b0, s50);
            s51 = _mm256_fmadd_ps(a5, b1, s51);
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

    float* out = out_row0;
    auto store_row = [&](__m256 s0, __m256 s1) noexcept {
        if (accumulate) {
            s0 = _mm256_add_ps(_mm256_loadu_ps(out), s0);
            s1 = _mm256_add_ps(_mm256_loadu_ps(out + 8), s1);
        }
        _mm256_storeu_ps(out, s0);
        _mm256_storeu_ps(out + 8, s1);
        out += output_m_stride;
    };

    store_row(s00, s01);
    if constexpr (Rows >= 2) {
        store_row(s10, s11);
    }

    if constexpr (Rows >= 3) {
        store_row(s20, s21);
    }

    if constexpr (Rows >= 4) {
        store_row(s30, s31);
    }

    if constexpr (Rows >= 6) {
        store_row(s40, s41);
        store_row(s50, s51);
    }
}

// Rows x 8 N-contiguous tail tile over one K panel. Masked tiles use the
// supplied column mask for loads and stores; unmasked full-width tiles use
// unaligned 8-wide vector loads/stores. Each row keeps independent even/odd K
// accumulator chains and merges them before the store.
template<int Rows, int KUnroll = 4, bool Masked = true>
void AccumulateF32NContigTileNx8Avx2(const float* lhs,
                                     const float* rhs,
                                     float* output,
                                     int64_t lhs_m_stride,
                                     int64_t rhs_k_stride,
                                     int64_t output_m_stride,
                                     int64_t kc_len,
                                     __m256i mask,
                                     bool accumulate) noexcept {
    static_assert(Rows == 1 || Rows == 2 || Rows == 3 || Rows == 4 || Rows == 6);
    static_assert(KUnroll == 2 || KUnroll == 4);
    if constexpr (!Masked) {
        UNUSED(mask);
    }

    const float* const r0 = lhs;
    const float* r1 = nullptr;
    const float* r2 = nullptr;
    const float* r3 = nullptr;
    const float* r4 = nullptr;
    const float* r5 = nullptr;
    if constexpr (Rows >= 2) {
        r1 = r0 + lhs_m_stride;
    }

    if constexpr (Rows >= 3) {
        r2 = r1 + lhs_m_stride;
    }

    if constexpr (Rows >= 4) {
        r3 = r2 + lhs_m_stride;
    }

    if constexpr (Rows >= 6) {
        r4 = r3 + lhs_m_stride;
        r5 = r4 + lhs_m_stride;
    }

    __m256 even0 = _mm256_setzero_ps();
    __m256 even1 = _mm256_setzero_ps();
    __m256 even2 = _mm256_setzero_ps();
    __m256 even3 = _mm256_setzero_ps();
    __m256 even4 = _mm256_setzero_ps();
    __m256 even5 = _mm256_setzero_ps();
    __m256 odd0 = _mm256_setzero_ps();
    __m256 odd1 = _mm256_setzero_ps();
    __m256 odd2 = _mm256_setzero_ps();
    __m256 odd3 = _mm256_setzero_ps();
    __m256 odd4 = _mm256_setzero_ps();
    __m256 odd5 = _mm256_setzero_ps();

    auto load = [&](const float* src) noexcept -> __m256 {
        if constexpr (Masked) {
            return _mm256_maskload_ps(src, mask);
        } else {
            return _mm256_loadu_ps(src);
        }
    };

    float* out = output;
    auto store_row = [&](__m256 s) noexcept {
        if (accumulate) {
            s = _mm256_add_ps(load(out), s);
        }

        if constexpr (Masked) {
            _mm256_maskstore_ps(out, mask, s);
        } else {
            _mm256_storeu_ps(out, s);
        }
        out += output_m_stride;
    };

    const float* b_row = rhs;
    auto process_even_k = [&](int64_t inner_k) noexcept {
        const __m256 b = load(b_row);
        even0 = _mm256_fmadd_ps(_mm256_broadcast_ss(r0 + inner_k), b, even0);
        if constexpr (Rows >= 2) {
            even1 = _mm256_fmadd_ps(_mm256_broadcast_ss(r1 + inner_k), b, even1);
        }

        if constexpr (Rows >= 3) {
            even2 = _mm256_fmadd_ps(_mm256_broadcast_ss(r2 + inner_k), b, even2);
        }

        if constexpr (Rows >= 4) {
            even3 = _mm256_fmadd_ps(_mm256_broadcast_ss(r3 + inner_k), b, even3);
        }

        if constexpr (Rows >= 6) {
            even4 = _mm256_fmadd_ps(_mm256_broadcast_ss(r4 + inner_k), b, even4);
            even5 = _mm256_fmadd_ps(_mm256_broadcast_ss(r5 + inner_k), b, even5);
        }
        b_row += rhs_k_stride;
    };

    auto process_odd_k = [&](int64_t inner_k) noexcept {
        const __m256 b = load(b_row);
        odd0 = _mm256_fmadd_ps(_mm256_broadcast_ss(r0 + inner_k), b, odd0);
        if constexpr (Rows >= 2) {
            odd1 = _mm256_fmadd_ps(_mm256_broadcast_ss(r1 + inner_k), b, odd1);
        }

        if constexpr (Rows >= 3) {
            odd2 = _mm256_fmadd_ps(_mm256_broadcast_ss(r2 + inner_k), b, odd2);
        }

        if constexpr (Rows >= 4) {
            odd3 = _mm256_fmadd_ps(_mm256_broadcast_ss(r3 + inner_k), b, odd3);
        }

        if constexpr (Rows >= 6) {
            odd4 = _mm256_fmadd_ps(_mm256_broadcast_ss(r4 + inner_k), b, odd4);
            odd5 = _mm256_fmadd_ps(_mm256_broadcast_ss(r5 + inner_k), b, odd5);
        }
        b_row += rhs_k_stride;
    };

    int64_t k = 0;
    for (; k + KUnroll <= kc_len; k += KUnroll) {
        process_even_k(k);
        if constexpr (KUnroll >= 2) {
            process_odd_k(k + 1);
        }

        if constexpr (KUnroll >= 4) {
            process_even_k(k + 2);
            process_odd_k(k + 3);
        }
    }

    if constexpr (KUnroll == 2) {
        if (k < kc_len) {
            process_even_k(k);
        }
    } else {
        if (k < kc_len) {
            process_even_k(k);
            ++k;
        }
        if (k < kc_len) {
            process_odd_k(k);
            ++k;
        }
        if (k < kc_len) {
            process_even_k(k);
        }
    }

    even0 = _mm256_add_ps(even0, odd0);
    if constexpr (Rows >= 2) {
        even1 = _mm256_add_ps(even1, odd1);
    }

    if constexpr (Rows >= 3) {
        even2 = _mm256_add_ps(even2, odd2);
    }

    if constexpr (Rows >= 4) {
        even3 = _mm256_add_ps(even3, odd3);
    }

    if constexpr (Rows >= 6) {
        even4 = _mm256_add_ps(even4, odd4);
        even5 = _mm256_add_ps(even5, odd5);
    }

    store_row(even0);
    if constexpr (Rows >= 2) {
        store_row(even1);
    }

    if constexpr (Rows >= 3) {
        store_row(even2);
    }

    if constexpr (Rows >= 4) {
        store_row(even3);
    }

    if constexpr (Rows >= 6) {
        store_row(even4);
        store_row(even5);
    }
}

// Exact 1/2/3-row x 32-column N-contiguous tiles for the tiny-M strategy.
// Four 8-wide vectors per row replace the 2/1-row split, so each B stripe is
// read once and the wider contiguous row access amortizes bounded K panels.
// `accumulate=false` overwrites the first panel; later panels add at store time.
template<int Rows, int KUnroll = 2>
void AccumulateF32TinyMTileNx32Avx2(const float* buf_a,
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

    const float* b_row = buf_b;
    auto process_k = [&](int64_t inner_k) noexcept {
        if constexpr (Rows == 3) {
            const __m256 b0 = _mm256_loadu_ps(b_row);
            s00 = _mm256_fmadd_ps(_mm256_broadcast_ss(r0 + inner_k), b0, s00);
            s10 = _mm256_fmadd_ps(_mm256_broadcast_ss(r1 + inner_k), b0, s10);
            s20 = _mm256_fmadd_ps(_mm256_broadcast_ss(r2 + inner_k), b0, s20);
            const __m256 b1 = _mm256_loadu_ps(b_row + 8);
            s01 = _mm256_fmadd_ps(_mm256_broadcast_ss(r0 + inner_k), b1, s01);
            s11 = _mm256_fmadd_ps(_mm256_broadcast_ss(r1 + inner_k), b1, s11);
            s21 = _mm256_fmadd_ps(_mm256_broadcast_ss(r2 + inner_k), b1, s21);
            const __m256 b2 = _mm256_loadu_ps(b_row + 16);
            s02 = _mm256_fmadd_ps(_mm256_broadcast_ss(r0 + inner_k), b2, s02);
            s12 = _mm256_fmadd_ps(_mm256_broadcast_ss(r1 + inner_k), b2, s12);
            s22 = _mm256_fmadd_ps(_mm256_broadcast_ss(r2 + inner_k), b2, s22);
            const __m256 b3 = _mm256_loadu_ps(b_row + 24);
            s03 = _mm256_fmadd_ps(_mm256_broadcast_ss(r0 + inner_k), b3, s03);
            s13 = _mm256_fmadd_ps(_mm256_broadcast_ss(r1 + inner_k), b3, s13);
            s23 = _mm256_fmadd_ps(_mm256_broadcast_ss(r2 + inner_k), b3, s23);
        } else {
            const __m256 b0 = _mm256_loadu_ps(b_row);
            const __m256 b1 = _mm256_loadu_ps(b_row + 8);
            const __m256 b2 = _mm256_loadu_ps(b_row + 16);
            const __m256 b3 = _mm256_loadu_ps(b_row + 24);
            const __m256 a0 = _mm256_broadcast_ss(r0 + inner_k);
            s00 = _mm256_fmadd_ps(a0, b0, s00);
            s01 = _mm256_fmadd_ps(a0, b1, s01);
            s02 = _mm256_fmadd_ps(a0, b2, s02);
            s03 = _mm256_fmadd_ps(a0, b3, s03);
            if constexpr (Rows >= 2) {
                const __m256 a1 = _mm256_broadcast_ss(r1 + inner_k);
                s10 = _mm256_fmadd_ps(a1, b0, s10);
                s11 = _mm256_fmadd_ps(a1, b1, s11);
                s12 = _mm256_fmadd_ps(a1, b2, s12);
                s13 = _mm256_fmadd_ps(a1, b3, s13);
            }
        }
        b_row += rhs_k_stride;
    };

    if constexpr (Rows == 1 && KUnroll == 2) {
        // Pair K steps into even/odd chains to hide FMA latency with four
        // output vectors, then merge before the store.
        __m256 o00 = _mm256_setzero_ps();
        __m256 o01 = _mm256_setzero_ps();
        __m256 o02 = _mm256_setzero_ps();
        __m256 o03 = _mm256_setzero_ps();
        auto process_odd_k = [&](int64_t inner_k) noexcept {
            const __m256 b0 = _mm256_loadu_ps(b_row);
            const __m256 b1 = _mm256_loadu_ps(b_row + 8);
            const __m256 b2 = _mm256_loadu_ps(b_row + 16);
            const __m256 b3 = _mm256_loadu_ps(b_row + 24);
            const __m256 a0 = _mm256_broadcast_ss(r0 + inner_k);
            o00 = _mm256_fmadd_ps(a0, b0, o00);
            o01 = _mm256_fmadd_ps(a0, b1, o01);
            o02 = _mm256_fmadd_ps(a0, b2, o02);
            o03 = _mm256_fmadd_ps(a0, b3, o03);
            b_row += rhs_k_stride;
        };

        int64_t k = 0;
        for (; k + 2 <= kc_len; k += 2) {
            process_k(k);
            process_odd_k(k + 1);
        }

        if (k < kc_len) {
            process_k(k);
        }

        s00 = _mm256_add_ps(s00, o00);
        s01 = _mm256_add_ps(s01, o01);
        s02 = _mm256_add_ps(s02, o02);
        s03 = _mm256_add_ps(s03, o03);
    } else {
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

// NOLINTEND(portability-simd-intrinsics)

} // namespace aethermind::cpu::detail
#endif
