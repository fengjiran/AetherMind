#ifndef AETHERMIND_BACKEND_CPU_KERNELS_GEMM_GEMM_AVX2_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_GEMM_GEMM_AVX2_INTERNAL_H

/// @file gemm_avx2_internal.h
/// @brief Shared dtype-agnostic AVX2 GEMM constants, B-operand adapters, B-panel
///        packing and F32 tile kernels.
///
/// Only translation units compiled with AVX2 and FMA enabled (`-mavx2 -mfma`)
/// may include this header: it exposes `<immintrin.h>` types and intrinsics
/// whose inline definitions are compiled into every consuming TU.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace aethermind::cpu::detail {

inline constexpr int64_t kGemmAvx2KContiguousKC = 512;
inline constexpr int64_t kGemmAvx2NContiguousKC = 128;
inline constexpr int64_t kGemmAvx2NR = 16;
inline constexpr int64_t kGemmAvx2MR6 = 6;
inline constexpr int64_t kGemmAvx2MB = 48;

/// @brief B-operand adapter for plain F32 rows consumed by PackGemmBPanelAvx2.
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
// each transposed row to eight adjacent N lanes of the F32 compute panel.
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

// Packs NR full B rows (row stride in bytes) into the k-major panel layout
// used by the F32 tile kernels: full 8x8 K blocks are transposed with
// TransposeGemmBBlock8x8Avx2, the K remainder is scalar. With TrackMagnitude the
// largest finite |B element| is returned; otherwise the return value is 0.
template<class BOperandOps, bool TrackMagnitude>
float PackGemmBPanelAvx2(const std::byte* rhs, size_t row_bytes,
                         int64_t kc, float* panel) noexcept {
    static_assert(kGemmAvx2NR % 8 == 0);
    __m256 max_vector = _mm256_setzero_ps();
    float max_tail = 0.0f;
    // Pack eight B rows at a time to limit active source lines when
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
            TransposeGemmBBlock8x8Avx2(rows, panel + k * kGemmAvx2NR + col);
        }

        for (; k < kc; ++k) {
            const auto* src = stripe + k * BOperandOps::kElementBytes;
            for (size_t lane = 0; lane < 8; ++lane) {
                const float value = BOperandOps::LoadOne(src + lane * row_bytes);
                panel[k * kGemmAvx2NR + col + lane] = value;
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

// Nx16 F32 accumulation tile (Rows in {1, 2, 4, 6}): two independent 8-wide
// accumulator chains per row span the 16 output columns, and the K loop is
// unrolled by 4 to amortize loop overhead. With Rows=6 the twelve chains keep
// both FMA ports busy; smaller tiles cover M-tail rows with the same panel flow
// instead of falling back to the unpacked small-M kernel. A is read directly
// from strided rows via scalar broadcast; the B panel is k-major with an NR=16
// row stride. `accumulate=false` overwrites the output tile and is used by the
// first K panel; later panels add their partial sums. The accumulators are
// explicit named scalars per row count so GCC keeps them in YMM instead of
// materializing an indexed array on the stack.
template<int Rows, int KUnroll = 4>
void AccumulateF32TileNx16Avx2(const float* buf_a,
                               const float* buf_b,
                               int64_t kc_len,
                               int64_t output_m_stride,
                               float* out_row0,
                               int64_t lhs_row_stride,
                               bool accumulate = true) noexcept {
    static_assert(Rows == 1 || Rows == 2 || Rows == 4 || Rows == 6);
    static_assert(KUnroll == 1 || KUnroll == 4);
    const float* const r0 = buf_a;
    const float* const r1 = r0 + lhs_row_stride;
    const float* const r2 = r1 + lhs_row_stride;
    const float* const r3 = r2 + lhs_row_stride;
    const float* const r4 = r3 + lhs_row_stride;
    const float* const r5 = r4 + lhs_row_stride;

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

    auto update_row = [](const float* lhs, const __m256& b0, const __m256& b1,
                         __m256& s0, __m256& s1) noexcept {
        const __m256 a = _mm256_broadcast_ss(lhs);
        s0 = _mm256_fmadd_ps(a, b0, s0);
        s1 = _mm256_fmadd_ps(a, b1, s1);
    };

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

    int64_t kk = 0;
    for (; kk + KUnroll <= kc_len; kk += KUnroll) {
        for (int s = 0; s < KUnroll; ++s) {
            const int64_t k = kk + s;
            const __m256 b0 = _mm256_load_ps(buf_b + k * kGemmAvx2NR);
            const __m256 b1 = _mm256_load_ps(buf_b + k * kGemmAvx2NR + 8);
            update_row(r0 + k, b0, b1, s00, s01);
            if constexpr (Rows >= 2) {
                update_row(r1 + k, b0, b1, s10, s11);
            }

            if constexpr (Rows >= 4) {
                update_row(r2 + k, b0, b1, s20, s21);
                update_row(r3 + k, b0, b1, s30, s31);
            }

            if constexpr (Rows >= 6) {
                update_row(r4 + k, b0, b1, s40, s41);
                update_row(r5 + k, b0, b1, s50, s51);
            }
        }
    }

    for (; kk < kc_len; ++kk) {
        const __m256 b0 = _mm256_load_ps(buf_b + kk * kGemmAvx2NR);
        const __m256 b1 = _mm256_load_ps(buf_b + kk * kGemmAvx2NR + 8);
        update_row(r0 + kk, b0, b1, s00, s01);
        if constexpr (Rows >= 2) {
            update_row(r1 + kk, b0, b1, s10, s11);
        }

        if constexpr (Rows >= 4) {
            update_row(r2 + kk, b0, b1, s20, s21);
            update_row(r3 + kk, b0, b1, s30, s31);
        }

        if constexpr (Rows >= 6) {
            update_row(r4 + kk, b0, b1, s40, s41);
            update_row(r5 + kk, b0, b1, s50, s51);
        }
    }

    store_row(s00, s01);
    if constexpr (Rows >= 2) {
        store_row(s10, s11);
    }

    if constexpr (Rows >= 4) {
        store_row(s20, s21);
        store_row(s30, s31);
    }

    if constexpr (Rows >= 6) {
        store_row(s40, s41);
        store_row(s50, s51);
    }
}

// Rows x 16 N-contiguous tile over one K panel. The first panel overwrites the
// output; later panels accumulate into it. Rows=6 and Rows=4 unroll K by 2 so
// several strided B rows overlap without spilling the accumulator chains;
// smaller row counts unroll K by 4.
template<int Rows, int KUnroll = 4>
void AccumulateF32NContiguousTileNx16Avx2(const float* lhs, const float* rhs, float* output,
                                          int64_t lhs_m_stride, int64_t rhs_k_stride,
                                          int64_t output_m_stride, int64_t kc_len,
                                          bool accumulate) noexcept {
    static_assert(Rows == 1 || Rows == 2 || Rows == 4 || Rows == 6);
    static_assert(KUnroll == 2 || KUnroll == 4);
    const float* a0 = lhs;
    const float* a1 = Rows >= 2 ? a0 + lhs_m_stride : a0;
    const float* a2 = Rows >= 4 ? a1 + lhs_m_stride : a1;
    const float* a3 = Rows >= 4 ? a2 + lhs_m_stride : a2;
    const float* a4 = Rows >= 6 ? a3 + lhs_m_stride : a3;
    const float* a5 = Rows >= 6 ? a4 + lhs_m_stride : a4;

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

    float* out = output;
    if (accumulate) {
        s00 = _mm256_loadu_ps(out);
        s01 = _mm256_loadu_ps(out + 8);
        out += output_m_stride;
        if constexpr (Rows >= 2) {
            s10 = _mm256_loadu_ps(out);
            s11 = _mm256_loadu_ps(out + 8);
            out += output_m_stride;
        }
        if constexpr (Rows >= 4) {
            s20 = _mm256_loadu_ps(out);
            s21 = _mm256_loadu_ps(out + 8);
            out += output_m_stride;
            s30 = _mm256_loadu_ps(out);
            s31 = _mm256_loadu_ps(out + 8);
            out += output_m_stride;
        }
        if constexpr (Rows >= 6) {
            s40 = _mm256_loadu_ps(out);
            s41 = _mm256_loadu_ps(out + 8);
            out += output_m_stride;
            s50 = _mm256_loadu_ps(out);
            s51 = _mm256_loadu_ps(out + 8);
        }
    }

    auto update_row = [](const float* lhs_values, const __m256& b0, const __m256& b1,
                         __m256& s0, __m256& s1) noexcept {
        const __m256 a = _mm256_broadcast_ss(lhs_values);
        s0 = _mm256_fmadd_ps(a, b0, s0);
        s1 = _mm256_fmadd_ps(a, b1, s1);
    };

    const float* b_row = rhs;
    int64_t kk = 0;
    for (; kk + KUnroll <= kc_len; kk += KUnroll) {
        for (int s = 0; s < KUnroll; ++s) {
            const __m256 b0 = _mm256_loadu_ps(b_row);
            const __m256 b1 = _mm256_loadu_ps(b_row + 8);
            update_row(a0 + s, b0, b1, s00, s01);
            if constexpr (Rows >= 2) {
                update_row(a1 + s, b0, b1, s10, s11);
            }
            if constexpr (Rows >= 4) {
                update_row(a2 + s, b0, b1, s20, s21);
                update_row(a3 + s, b0, b1, s30, s31);
            }
            if constexpr (Rows >= 6) {
                update_row(a4 + s, b0, b1, s40, s41);
                update_row(a5 + s, b0, b1, s50, s51);
            }
            b_row += rhs_k_stride;
        }
        a0 += KUnroll;
        if constexpr (Rows >= 2) {
            a1 += KUnroll;
        }
        if constexpr (Rows >= 4) {
            a2 += KUnroll;
            a3 += KUnroll;
        }
        if constexpr (Rows >= 6) {
            a4 += KUnroll;
            a5 += KUnroll;
        }
    }

    for (; kk < kc_len; ++kk) {
        const __m256 b0 = _mm256_loadu_ps(b_row);
        const __m256 b1 = _mm256_loadu_ps(b_row + 8);
        update_row(a0, b0, b1, s00, s01);
        if constexpr (Rows >= 2) {
            update_row(a1, b0, b1, s10, s11);
        }
        if constexpr (Rows >= 4) {
            update_row(a2, b0, b1, s20, s21);
            update_row(a3, b0, b1, s30, s31);
        }
        if constexpr (Rows >= 6) {
            update_row(a4, b0, b1, s40, s41);
            update_row(a5, b0, b1, s50, s51);
        }
        ++a0;
        if constexpr (Rows >= 2) {
            ++a1;
        }
        if constexpr (Rows >= 4) {
            ++a2;
            ++a3;
        }
        if constexpr (Rows >= 6) {
            ++a4;
            ++a5;
        }
        b_row += rhs_k_stride;
    }

    out = output;
    _mm256_storeu_ps(out, s00);
    _mm256_storeu_ps(out + 8, s01);
    out += output_m_stride;
    if constexpr (Rows >= 2) {
        _mm256_storeu_ps(out, s10);
        _mm256_storeu_ps(out + 8, s11);
        out += output_m_stride;
    }
    if constexpr (Rows >= 4) {
        _mm256_storeu_ps(out, s20);
        _mm256_storeu_ps(out + 8, s21);
        out += output_m_stride;
        _mm256_storeu_ps(out, s30);
        _mm256_storeu_ps(out + 8, s31);
        out += output_m_stride;
    }
    if constexpr (Rows >= 6) {
        _mm256_storeu_ps(out, s40);
        _mm256_storeu_ps(out + 8, s41);
        out += output_m_stride;
        _mm256_storeu_ps(out, s50);
        _mm256_storeu_ps(out + 8, s51);
    }
}

// Rows x 8 N-contiguous tail tile over one K panel. Tail loads and stores use
// the supplied column mask; a full 8-column block passes an all-active mask.
// One accumulator per row keeps the 6-row tile and its mask inside YMM.
template<int Rows, int KUnroll = 4>
void AccumulateF32NContiguousTileNx8Avx2(const float* lhs, const float* rhs, float* output,
                                         int64_t lhs_m_stride, int64_t rhs_k_stride,
                                         int64_t output_m_stride, int64_t depth,
                                         bool accumulate, __m256i mask) noexcept {
    static_assert(Rows == 1 || Rows == 2 || Rows == 4 || Rows == 6);
    static_assert(KUnroll == 2 || KUnroll == 4);
    const float* a0 = lhs;
    const float* a1 = Rows >= 2 ? a0 + lhs_m_stride : a0;
    const float* a2 = Rows >= 4 ? a1 + lhs_m_stride : a1;
    const float* a3 = Rows >= 4 ? a2 + lhs_m_stride : a2;
    const float* a4 = Rows >= 6 ? a3 + lhs_m_stride : a3;
    const float* a5 = Rows >= 6 ? a4 + lhs_m_stride : a4;

    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    __m256 s4 = _mm256_setzero_ps();
    __m256 s5 = _mm256_setzero_ps();

    auto load_columns = [&](const float* source) noexcept -> __m256 {
        return _mm256_maskload_ps(source, mask);
    };
    auto store_columns = [&](float* destination, const __m256& value) noexcept {
        _mm256_maskstore_ps(destination, mask, value);
    };
    auto update_row = [](const float* lhs_values, const __m256& b, __m256& s) noexcept {
        const __m256 a = _mm256_broadcast_ss(lhs_values);
        s = _mm256_fmadd_ps(a, b, s);
    };

    float* out = output;
    if (accumulate) {
        s0 = load_columns(out);
        out += output_m_stride;
        if constexpr (Rows >= 2) {
            s1 = load_columns(out);
            out += output_m_stride;
        }
        if constexpr (Rows >= 4) {
            s2 = load_columns(out);
            out += output_m_stride;
            s3 = load_columns(out);
            out += output_m_stride;
        }
        if constexpr (Rows >= 6) {
            s4 = load_columns(out);
            out += output_m_stride;
            s5 = load_columns(out);
        }
    }

    const float* b_row = rhs;
    int64_t kk = 0;
    for (; kk + KUnroll <= depth; kk += KUnroll) {
        for (int s = 0; s < KUnroll; ++s) {
            const __m256 b = load_columns(b_row);
            update_row(a0 + s, b, s0);
            if constexpr (Rows >= 2) {
                update_row(a1 + s, b, s1);
            }
            if constexpr (Rows >= 4) {
                update_row(a2 + s, b, s2);
                update_row(a3 + s, b, s3);
            }
            if constexpr (Rows >= 6) {
                update_row(a4 + s, b, s4);
                update_row(a5 + s, b, s5);
            }
            b_row += rhs_k_stride;
        }
        a0 += KUnroll;
        if constexpr (Rows >= 2) {
            a1 += KUnroll;
        }
        if constexpr (Rows >= 4) {
            a2 += KUnroll;
            a3 += KUnroll;
        }
        if constexpr (Rows >= 6) {
            a4 += KUnroll;
            a5 += KUnroll;
        }
    }

    for (; kk < depth; ++kk) {
        const __m256 b = load_columns(b_row);
        update_row(a0, b, s0);
        if constexpr (Rows >= 2) {
            update_row(a1, b, s1);
        }
        if constexpr (Rows >= 4) {
            update_row(a2, b, s2);
            update_row(a3, b, s3);
        }
        if constexpr (Rows >= 6) {
            update_row(a4, b, s4);
            update_row(a5, b, s5);
        }
        ++a0;
        if constexpr (Rows >= 2) {
            ++a1;
        }
        if constexpr (Rows >= 4) {
            ++a2;
            ++a3;
        }
        if constexpr (Rows >= 6) {
            ++a4;
            ++a5;
        }
        b_row += rhs_k_stride;
    }

    out = output;
    store_columns(out, s0);
    out += output_m_stride;
    if constexpr (Rows >= 2) {
        store_columns(out, s1);
        out += output_m_stride;
    }
    if constexpr (Rows >= 4) {
        store_columns(out, s2);
        out += output_m_stride;
        store_columns(out, s3);
        out += output_m_stride;
    }
    if constexpr (Rows >= 6) {
        store_columns(out, s4);
        out += output_m_stride;
        store_columns(out, s5);
    }
}

// NOLINTEND(portability-simd-intrinsics)

} // namespace aethermind::cpu::detail
#endif
