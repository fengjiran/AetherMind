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

inline constexpr int64_t kGemmAvx2KC = 512;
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
template<int Rows>
void AccumulateF32TileNx16Avx2(const float* buf_a,
                               const float* buf_b,
                               int64_t kc_len,
                               int64_t output_m_stride,
                               float* out_row0,
                               int64_t lhs_row_stride,
                               bool accumulate = true) noexcept {
    static_assert(Rows == 1 || Rows == 2 || Rows == 4 || Rows == 6);
    auto run_k_steps = [&](auto&& apply) noexcept {
        int64_t kk = 0;
        for (; kk + 4 <= kc_len; kk += 4) {
            for (int s = 0; s < 4; ++s) {
                const int64_t k = kk + s;
                const __m256 b0 = _mm256_load_ps(buf_b + k * kGemmAvx2NR);
                const __m256 b1 = _mm256_load_ps(buf_b + k * kGemmAvx2NR + 8);
                apply(k, b0, b1);
            }
        }

        for (; kk < kc_len; ++kk) {
            const __m256 b0 = _mm256_load_ps(buf_b + kk * kGemmAvx2NR);
            const __m256 b1 = _mm256_load_ps(buf_b + kk * kGemmAvx2NR + 8);
            apply(kk, b0, b1);
        }
    };

    auto store_row = [&](float* out, __m256 s0, __m256 s1) noexcept {
        if (accumulate) {
            s0 = _mm256_add_ps(_mm256_loadu_ps(out), s0);
            s1 = _mm256_add_ps(_mm256_loadu_ps(out + 8), s1);
        }
        _mm256_storeu_ps(out, s0);
        _mm256_storeu_ps(out + 8, s1);
    };

    if constexpr (Rows == 6) {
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
        run_k_steps([&](int64_t k, const __m256& b0, const __m256& b1) noexcept {
            const __m256 x0 = _mm256_broadcast_ss(r0 + k);
            s00 = _mm256_fmadd_ps(x0, b0, s00);
            s01 = _mm256_fmadd_ps(x0, b1, s01);
            const __m256 x1 = _mm256_broadcast_ss(r1 + k);
            s10 = _mm256_fmadd_ps(x1, b0, s10);
            s11 = _mm256_fmadd_ps(x1, b1, s11);
            const __m256 x2 = _mm256_broadcast_ss(r2 + k);
            s20 = _mm256_fmadd_ps(x2, b0, s20);
            s21 = _mm256_fmadd_ps(x2, b1, s21);
            const __m256 x3 = _mm256_broadcast_ss(r3 + k);
            s30 = _mm256_fmadd_ps(x3, b0, s30);
            s31 = _mm256_fmadd_ps(x3, b1, s31);
            const __m256 x4 = _mm256_broadcast_ss(r4 + k);
            s40 = _mm256_fmadd_ps(x4, b0, s40);
            s41 = _mm256_fmadd_ps(x4, b1, s41);
            const __m256 x5 = _mm256_broadcast_ss(r5 + k);
            s50 = _mm256_fmadd_ps(x5, b0, s50);
            s51 = _mm256_fmadd_ps(x5, b1, s51);
        });
        float* out = out_row0;
        store_row(out, s00, s01);
        out += output_m_stride;
        store_row(out, s10, s11);
        out += output_m_stride;
        store_row(out, s20, s21);
        out += output_m_stride;
        store_row(out, s30, s31);
        out += output_m_stride;
        store_row(out, s40, s41);
        out += output_m_stride;
        store_row(out, s50, s51);
    } else if constexpr (Rows == 4) {
        const float* const r0 = buf_a;
        const float* const r1 = r0 + lhs_row_stride;
        const float* const r2 = r1 + lhs_row_stride;
        const float* const r3 = r2 + lhs_row_stride;
        __m256 s00 = _mm256_setzero_ps();
        __m256 s01 = _mm256_setzero_ps();
        __m256 s10 = _mm256_setzero_ps();
        __m256 s11 = _mm256_setzero_ps();
        __m256 s20 = _mm256_setzero_ps();
        __m256 s21 = _mm256_setzero_ps();
        __m256 s30 = _mm256_setzero_ps();
        __m256 s31 = _mm256_setzero_ps();
        run_k_steps([&](int64_t k, const __m256& b0, const __m256& b1) noexcept {
            const __m256 x0 = _mm256_broadcast_ss(r0 + k);
            s00 = _mm256_fmadd_ps(x0, b0, s00);
            s01 = _mm256_fmadd_ps(x0, b1, s01);
            const __m256 x1 = _mm256_broadcast_ss(r1 + k);
            s10 = _mm256_fmadd_ps(x1, b0, s10);
            s11 = _mm256_fmadd_ps(x1, b1, s11);
            const __m256 x2 = _mm256_broadcast_ss(r2 + k);
            s20 = _mm256_fmadd_ps(x2, b0, s20);
            s21 = _mm256_fmadd_ps(x2, b1, s21);
            const __m256 x3 = _mm256_broadcast_ss(r3 + k);
            s30 = _mm256_fmadd_ps(x3, b0, s30);
            s31 = _mm256_fmadd_ps(x3, b1, s31);
        });
        float* out = out_row0;
        store_row(out, s00, s01);
        out += output_m_stride;
        store_row(out, s10, s11);
        out += output_m_stride;
        store_row(out, s20, s21);
        out += output_m_stride;
        store_row(out, s30, s31);
    } else if constexpr (Rows == 2) {
        const float* const r0 = buf_a;
        const float* const r1 = r0 + lhs_row_stride;
        __m256 s00 = _mm256_setzero_ps();
        __m256 s01 = _mm256_setzero_ps();
        __m256 s10 = _mm256_setzero_ps();
        __m256 s11 = _mm256_setzero_ps();
        run_k_steps([&](int64_t k, const __m256& b0, const __m256& b1) noexcept {
            const __m256 x0 = _mm256_broadcast_ss(r0 + k);
            s00 = _mm256_fmadd_ps(x0, b0, s00);
            s01 = _mm256_fmadd_ps(x0, b1, s01);
            const __m256 x1 = _mm256_broadcast_ss(r1 + k);
            s10 = _mm256_fmadd_ps(x1, b0, s10);
            s11 = _mm256_fmadd_ps(x1, b1, s11);
        });
        float* out = out_row0;
        store_row(out, s00, s01);
        out += output_m_stride;
        store_row(out, s10, s11);
    } else {
        const float* const r0 = buf_a;
        __m256 s00 = _mm256_setzero_ps();
        __m256 s01 = _mm256_setzero_ps();
        run_k_steps([&](int64_t k, const __m256& b0, const __m256& b1) noexcept {
            const __m256 x0 = _mm256_broadcast_ss(r0 + k);
            s00 = _mm256_fmadd_ps(x0, b0, s00);
            s01 = _mm256_fmadd_ps(x0, b1, s01);
        });
        store_row(out_row0, s00, s01);
    }
}

// NOLINTEND(portability-simd-intrinsics)

} // namespace aethermind::cpu::detail
#endif
