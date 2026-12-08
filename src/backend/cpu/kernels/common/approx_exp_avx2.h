#ifndef AETHERMIND_BACKEND_CPU_KERNELS_COMMON_EXP_AVX2_H
#define AETHERMIND_BACKEND_CPU_KERNELS_COMMON_EXP_AVX2_H

#include <immintrin.h>

namespace aethermind::cpu::detail {
namespace {

constexpr float kMinApproxExpNegativeInput = -87.0f;

// NOLINTBEGIN(portability-simd-intrinsics)
/// Approximates exp(x) for eight finite FP32 inputs in [-87, 0] with
/// round-to-nearest. The caller handles inputs outside this domain.
__m256 ApproxExpNegativeAvx2(__m256 x) noexcept {
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0x1.715476p+0f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // Split ln(2) to keep the remainder accurate. The scale 2^n is normal
    // throughout the input range and can be constructed from its biased exponent.
    const __m256 high = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x);
    const __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f), high);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(1.0F / 5040.0F), r,
                               _mm256_set1_ps(1.0f / 720.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i bias = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(bias, 23)));
}
// NOLINTEND(portability-simd-intrinsics)

} // namespace
} // namespace aethermind::cpu::detail

#endif
