#include "aethermind/backend/cpu/kernels/common/simd_utils.h"
#include "dot_product_internal.h"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace aethermind::cpu::detail {
namespace {

#if defined(__AVX2__) && defined(__FMA__)

// Lane width of one accumulator chain. Every vector stage below the main
// block is a multiple of this, so each tail stage executes at most once.
constexpr std::size_t kLanes = 8;
constexpr std::size_t kMainBlock = 64; // 8 chains x 8 lanes
constexpr std::size_t kTail32 = 32;
constexpr std::size_t kTail16 = 16;

#endif

} // namespace

#if defined(__AVX2__) && defined(__FMA__)

// NOLINTBEGIN(portability-simd-intrinsics)
// These entry points are intentionally AVX2/FMA-specific; per-ISA kernels are
// the backend's design, so the portability check does not apply.
float DotProductF32Avx2(const float* a, const float* b, std::size_t n) noexcept {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    __m256 sum4 = _mm256_setzero_ps();
    __m256 sum5 = _mm256_setzero_ps();
    __m256 sum6 = _mm256_setzero_ps();
    __m256 sum7 = _mm256_setzero_ps();

    std::size_t i = 0;
    for (; i + kMainBlock <= n; i += kMainBlock) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), sum1);
        sum2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), sum2);
        sum3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), sum3);
        sum4 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 32), _mm256_loadu_ps(b + i + 32), sum4);
        sum5 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 40), _mm256_loadu_ps(b + i + 40), sum5);
        sum6 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 48), _mm256_loadu_ps(b + i + 48), sum6);
        sum7 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 56), _mm256_loadu_ps(b + i + 56), sum7);
    }

    if (i + kTail32 <= n) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), sum1);
        sum2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), sum2);
        sum3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), sum3);
        i += kTail32;
    }

    if (i + kTail16 <= n) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), sum1);
        i += kTail16;
    }

    if (i + kLanes <= n) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
        i += kLanes;
    }

    const __m256 total01 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    const __m256 total23 = _mm256_add_ps(_mm256_add_ps(sum4, sum5), _mm256_add_ps(sum6, sum7));
    float result = HorizontalSumAvx2(_mm256_add_ps(total01, total23));
    for (; i < n; ++i) {
        result += a[i] * b[i];
    }
    return result;
}
// NOLINTEND(portability-simd-intrinsics)

#endif

} // namespace aethermind::cpu::detail
