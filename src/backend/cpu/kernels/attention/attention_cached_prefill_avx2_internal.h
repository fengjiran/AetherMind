#ifndef AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_CACHED_PREFILL_AVX2_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_CACHED_PREFILL_AVX2_INTERNAL_H

#include "attention_prefill_avx2_internal.h"

namespace aethermind::cpu::detail {
namespace {

// The prototype covers the 2048-token target without hot-path allocation.
constexpr size_t kCachedHeadDim = 64;
constexpr size_t kCachedPrefillMaxKeys = 2048;

void AccumulateCachedPrefillPair(const float* q0, const float* q1, float* out0, float* out1,
                                 size_t /* dims */, float scale, const std::byte* keys,
                                 const std::byte* values, size_t stride, size_t end0) noexcept {
    constexpr size_t dims = kCachedHeadDim;
    const size_t end1 = end0 + 1;
    if (end1 > kCachedPrefillMaxKeys) {
        AccumulateHeadPair<KVElement::kF32, true>(q0, q1, out0, out1, dims, scale,
                                                  keys, values, stride, end0);
        return;
    }

    alignas(32) float scores[2][kCachedPrefillMaxKeys];
    HeadPair maximum{-std::numeric_limits<float>::infinity(),
                     -std::numeric_limits<float>::infinity()};
    bool exceptional = false;
    for (size_t token = 0; token < end0; ++token) {
        const auto dot = DotPair<KVElement::kF32>(q0, q1, keys + token * stride, dims);
        const float first = dot.first * scale;
        const float second = dot.second * scale;
        scores[0][token] = first;
        scores[1][token] = second;
        exceptional |= !std::isfinite(first) || !std::isfinite(second);
        if (maximum.first < first) {
            maximum.first = first;
        }
        if (maximum.second < second) {
            maximum.second = second;
        }
    }
    const float tail = Dot<KVElement::kF32>(q1, keys + end0 * stride, dims) * scale;
    scores[1][end0] = tail;
    exceptional |= !std::isfinite(tail);
    if (maximum.second < tail) {
        maximum.second = tail;
    }
    if (exceptional) {
        // Recompute both rows with the original NaN/Inf comparison semantics.
        AccumulateHeadPair<KVElement::kF32, true>(q0, q1, out0, out1, dims, scale,
                                                  keys, values, stride, end0);
        return;
    }

    std::fill_n(out0, dims, 0.0F);
    std::fill_n(out1, dims, 0.0F);
    HeadPair denominator;
    for (size_t token = 0; token < end0; ++token) {
        const float weight0 = ::expf(scores[0][token] - maximum.first);
        const float weight1 = ::expf(scores[1][token] - maximum.second);
        denominator.first += weight0;
        denominator.second += weight1;
        const __m256 weights0 = _mm256_set1_ps(weight0);
        const __m256 weights1 = _mm256_set1_ps(weight1);
        const auto* value = values + token * stride;
        for (size_t d = 0; d < dims; d += 8) {
            const __m256 v = LoadEight<KVElement::kF32>(value + d * sizeof(float));
            _mm256_storeu_ps(out0 + d, _mm256_add_ps(_mm256_loadu_ps(out0 + d), _mm256_mul_ps(weights0, v)));
            _mm256_storeu_ps(out1 + d, _mm256_add_ps(_mm256_loadu_ps(out1 + d), _mm256_mul_ps(weights1, v)));
        }
    }
    const float tail_weight = ::expf(tail - maximum.second);
    denominator.second += tail_weight;
    const __m256 weights = _mm256_set1_ps(tail_weight);
    const auto* tail_value = values + end0 * stride;
    for (size_t d = 0; d < dims; d += 8) {
        const __m256 v = LoadEight<KVElement::kF32>(tail_value + d * sizeof(float));
        _mm256_storeu_ps(out1 + d, _mm256_add_ps(_mm256_loadu_ps(out1 + d), _mm256_mul_ps(weights, v)));
    }
    const __m256 norm0 = _mm256_set1_ps(denominator.first);
    const __m256 norm1 = _mm256_set1_ps(denominator.second);
    for (size_t d = 0; d < dims; d += 8) {
        _mm256_storeu_ps(out0 + d, _mm256_div_ps(_mm256_loadu_ps(out0 + d), norm0));
        _mm256_storeu_ps(out1 + d, _mm256_div_ps(_mm256_loadu_ps(out1 + d), norm1));
    }
}

} // namespace
} // namespace aethermind::cpu::detail

#endif
