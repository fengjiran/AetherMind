#ifndef AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_ONLINE_PREFILL_AVX2_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_ONLINE_PREFILL_AVX2_INTERNAL_H

#include "attention_pair_avx2_internal.h"

namespace aethermind::cpu::detail {
namespace {

constexpr size_t kOnlineHeadDim = 64;
constexpr size_t kOnlineBlockKeys = 64;
constexpr float kOnlineReplayLimit = static_cast<float>(1e-5 / std::numeric_limits<float>::epsilon());

struct OnlinePrefillRow {
    float scores[kOnlineBlockKeys];
    __m256 numerator[kOnlineHeadDim / 8]{};
    __m256 peak{};
    float maximum = -std::numeric_limits<float>::infinity();
    float denominator = 0.0F;
    bool rescaled = false;
    bool replay = false;

    void SaveScore(size_t slot, float score, float& block_max) noexcept {
        if (!__builtin_isfinite(score)) {
            replay = true;
            // Keep the shared traversal usable for the other row.
            score = 0.0F;
        }
        scores[slot] = score;
        if (score > block_max) {
            block_max = score;
        }
    }

    template<bool ReplayOnRescale>
    void BeginBlock(float block_max) noexcept {
        if (block_max <= maximum) {
            return;
        }
        if (denominator != 0.0F) {
            if constexpr (ReplayOnRescale) {
                // Changing the normalization point can accumulate enough rounding
                // error across decoder layers to perturb near-zero logits.
                replay = true;
                return;
            }
            const float factor = ::expf(maximum - block_max);
            denominator *= factor;
            for (auto& sum: numerator) {
                sum = _mm256_mul_ps(sum, _mm256_set1_ps(factor));
            }
            rescaled = true;
        }
        maximum = block_max;
    }

    __m256 Weight(size_t slot) noexcept {
        const float weight = ::expf(scores[slot] - maximum);
        denominator += weight;
        return _mm256_set1_ps(weight);
    }

    void Add(size_t group, __m256 weight, __m256 value) noexcept {
        auto& sum = numerator[group];
        sum = _mm256_add_ps(sum, _mm256_mul_ps(weight, value));
        peak = _mm256_max_ps(peak, _mm256_andnot_ps(_mm256_set1_ps(-0.0F), sum));
    }

    void Finish(const float* query, float* output, float scale, const std::byte* keys,
                const std::byte* values, size_t stride, size_t end) const noexcept {
        if (replay || (rescaled && _mm256_movemask_ps(_mm256_cmp_ps(peak, _mm256_set1_ps(kOnlineReplayLimit), _CMP_GT_OQ)))) {
            AccumulateHead<KVElement::kF32>(query, output, kOnlineHeadDim, scale, keys, values, stride, end);
            return;
        }
        for (size_t i = 0; i < kOnlineHeadDim / 8; ++i) {
            _mm256_storeu_ps(output + i * 8, _mm256_div_ps(numerator[i], _mm256_set1_ps(denominator)));
        }
    }
};

// Only pass a partner when it sees the token and still needs the online sum.
inline void AddOnlineToken(OnlinePrefillRow& row, OnlinePrefillRow* partner, size_t slot,
                           const std::byte* value) noexcept {
    const __m256 w1 = row.Weight(slot);
    const __m256 w0 = partner ? partner->Weight(slot) : _mm256_setzero_ps();
    __m256 invalid = _mm256_setzero_ps();
    for (size_t i = 0; i < kOnlineHeadDim / 8; ++i) {
        const __m256 v = LoadEight<KVElement::kF32>(value + i * 8 * sizeof(float));
        const __m256 magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0F), v);
        invalid = _mm256_or_ps(invalid, _mm256_cmp_ps(magnitude, _mm256_set1_ps(kOnlineReplayLimit), _CMP_NLE_UQ));
        row.Add(i, w1, v);
        if (partner) {
            partner->Add(i, w0, v);
        }
    }
    if (_mm256_movemask_ps(invalid)) {
        row.replay = true;
        if (partner) {
            partner->replay = true;
        }
    }
}

template<bool ReplayOnRescale>
void AccumulateOnlinePrefillPair(const float* q0, const float* q1, float* out0, float* out1,
                                 size_t /* dims */, float scale, const std::byte* keys,
                                 const std::byte* values, size_t stride, size_t end0) noexcept {
    OnlinePrefillRow first, second;
    const size_t end1 = end0 + 1;
    for (size_t begin = 0; begin < end1;) {
        const size_t count1 = std::min(kOnlineBlockKeys, end1 - begin);
        const size_t count0 = std::min(count1, end0 - begin);
        HeadPair block_max{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        for (size_t j = 0; j < count0; ++j) {
            const auto dot = DotPair<KVElement::kF32>(q0, q1, keys + (begin + j) * stride, kOnlineHeadDim);
            first.SaveScore(j, dot.first * scale, block_max.first);
            second.SaveScore(j, dot.second * scale, block_max.second);
        }
        if (count1 > count0) {
            const float dot = Dot<KVElement::kF32>(q1, keys + end0 * stride, kOnlineHeadDim);
            second.SaveScore(count0, dot * scale, block_max.second);
        }
        first.BeginBlock<ReplayOnRescale>(block_max.first);
        second.BeginBlock<ReplayOnRescale>(block_max.second);
        if (first.replay && second.replay) {
            break;
        }
        for (size_t j = 0; j < count0; ++j) {
            const auto* value = values + (begin + j) * stride;
            if (!second.replay) {
                AddOnlineToken(second, first.replay ? nullptr : &first, j, value);
            } else if (!first.replay) {
                AddOnlineToken(first, nullptr, j, value);
            } else {
                break;
            }
        }
        if (count1 > count0 && !second.replay) {
            AddOnlineToken(second, nullptr, count0, values + end0 * stride);
        }
        if (first.replay && second.replay) {
            break;
        }
        begin += count1;
    }
    first.Finish(q0, out0, scale, keys, values, stride, end0);
    second.Finish(q1, out1, scale, keys, values, stride, end1);
}

} // namespace
} // namespace aethermind::cpu::detail
#endif
