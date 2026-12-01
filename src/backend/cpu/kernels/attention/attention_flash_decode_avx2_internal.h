#ifndef AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_FLASH_DECODE_AVX2_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_FLASH_DECODE_AVX2_INTERNAL_H

#include "attention_decode_avx2_internal.h"

#include <array>

namespace aethermind::cpu::detail {
namespace {

constexpr size_t kFlashDecodeHeadDim = 64;
constexpr size_t kDecodeHeadVectors = kFlashDecodeHeadDim / 8;
constexpr size_t kDecodeBlockKeys = 64;
constexpr size_t kTargetDecodeSplitKeys = 256;
constexpr size_t kMaxDecodeSplits = 8;
// Use the same magnitude threshold as the online Prefill experiment.
constexpr float kDecodeReplayValueLimit = static_cast<float>(1e-5 / std::numeric_limits<float>::epsilon());

bool UseFlashDecode(const AttentionA32KernelArgs& args, const KVCacheReadBinding& read) noexcept {
    return args.head_dim == kFlashDecodeHeadDim && HasVectorWidth(args) && UseGroupedDecode(args, read);
}

struct DecodePartial {
    float maximum = kNegativeInfinity;
    float denominator = 0.0F;
    __m256 numerator[kDecodeHeadVectors]{};
    __m256 peak[kDecodeHeadVectors]{};
    bool rescaled = false;
    bool replay = false;
};

template<size_t Heads>
void AccumulateDecodeSplit(const float* query, float scale, const std::byte* keys, const std::byte* values,
                           size_t stride, size_t tokens, std::array<DecodePartial, Heads>& partials) noexcept {
    for (size_t begin = 0; begin < tokens;) {
        const size_t count = std::min(kDecodeBlockKeys, tokens - begin);
        float scores[Heads][kDecodeBlockKeys];
        float maximum[Heads];
        for (auto& value: maximum) {
            value = kNegativeInfinity;
        }
        for (size_t j = 0; j < count; ++j) {
            const auto* key = keys + (begin + j) * stride;
            if constexpr (Heads == 2) {
                const auto dot = DotPair<KVElementFormat::kF32>(query, query + kFlashDecodeHeadDim, key, kFlashDecodeHeadDim);
                scores[0][j] = dot.first * scale;
                scores[1][j] = dot.second * scale;
            } else {
                scores[0][j] = Dot<KVElementFormat::kF32>(query, key, kFlashDecodeHeadDim) * scale;
            }
            for (size_t h = 0; h < Heads; ++h) {
                const float score = scores[h][j];
                partials[h].replay |= !__builtin_isfinite(score);
                if (maximum[h] < score) {
                    maximum[h] = score;
                }
            }
        }
        for (size_t h = 0; h < Heads; ++h) {
            auto& partial = partials[h];
            if (partial.replay || maximum[h] <= partial.maximum) {
                continue;
            }
            if (partial.denominator != 0.0F) {
                const float factor = ::expf(partial.maximum - maximum[h]);
                partial.denominator *= factor;
                const __m256 factors = _mm256_set1_ps(factor);
                for (auto& component: partial.numerator) {
                    component = _mm256_mul_ps(component, factors);
                }
                partial.rescaled = true;
            }
            partial.maximum = maximum[h];
        }
        __m256 invalid_value = _mm256_setzero_ps();
        for (size_t j = 0; j < count; ++j) {
            __m256 weights[Heads];
            for (size_t h = 0; h < Heads; ++h) {
                auto& partial = partials[h];
                const float weight = partial.replay ? 0.0F : ::expf(scores[h][j] - partial.maximum);
                partial.denominator += weight;
                weights[h] = _mm256_set1_ps(weight);
            }
            const auto* value = values + (begin + j) * stride;
            for (size_t d = 0; d < kDecodeHeadVectors; ++d) {
                const __m256 v = LoadEight<KVElementFormat::kF32>(value + d * 8 * sizeof(float));
                const __m256 magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0F), v);
                invalid_value = _mm256_or_ps(invalid_value, _mm256_cmp_ps(
                                                                    magnitude, _mm256_set1_ps(kDecodeReplayValueLimit), _CMP_NLE_UQ));
                for (size_t h = 0; h < Heads; ++h) {
                    auto& partial = partials[h];
                    auto& sum = partial.numerator[d];
                    sum = _mm256_add_ps(sum, _mm256_mul_ps(weights[h], v));
                    partial.peak[d] = _mm256_max_ps(partial.peak[d], _mm256_andnot_ps(_mm256_set1_ps(-0.0F), sum));
                }
            }
        }
        if (_mm256_movemask_ps(invalid_value)) {
            for (auto& partial: partials) {
                partial.replay = true;
            }
            return;
        }
        begin += count;
    }
}

template<size_t Heads, size_t MaxSplits>
void AccumulateFlashDecodeHeads(const float* query, float* output, float scale, const std::byte* keys,
                                const std::byte* values, size_t stride, size_t key_end) noexcept {
    std::array<std::array<DecodePartial, Heads>, MaxSplits> splits;
    const size_t split_size = MaxSplits == 1 ? key_end : std::max(kTargetDecodeSplitKeys, (key_end - 1) / MaxSplits + 1);
    size_t count = 0;
    for (size_t begin = 0; begin < key_end;) {
        const size_t tokens = std::min(split_size, key_end - begin);
        AccumulateDecodeSplit(query, scale, keys + begin * stride, values + begin * stride,
                              stride, tokens, splits[count]);
        ++count;
        begin += tokens;
    }
    for (size_t h = 0; h < Heads; ++h) {
        auto* out = output + h * kFlashDecodeHeadDim;
        float maximum = kNegativeInfinity;
        bool reordered = count > 1;
        bool replay = false;
        for (size_t c = 0; c < count; ++c) {
            if (maximum < splits[c][h].maximum) {
                maximum = splits[c][h].maximum;
            }
            reordered |= splits[c][h].rescaled;
            replay |= splits[c][h].replay;
        }
        float denominator = 0.0F;
        __m256 numerator[kDecodeHeadVectors]{};
        if (!replay) {
            __m256 peak[kDecodeHeadVectors]{};
            for (size_t c = 0; c < count; ++c) {
                const auto& partial = splits[c][h];
                const float weight = ::expf(partial.maximum - maximum);
                denominator += weight * partial.denominator;
                const __m256 weights = _mm256_set1_ps(weight);
                for (size_t d = 0; d < kDecodeHeadVectors; ++d) {
                    auto& sum = numerator[d];
                    sum = _mm256_add_ps(sum, _mm256_mul_ps(weights, partial.numerator[d]));
                    peak[d] = _mm256_max_ps(_mm256_max_ps(peak[d], partial.peak[d]),
                                            _mm256_andnot_ps(_mm256_set1_ps(-0.0F), sum));
                }
            }
            if (reordered) {
                // Keep peaks before rescaling and during the merge. Large
                // partials can cancel after regrouping even with small V.
                // A small softmax denominator amplifies the residual error.
                const float normalized_limit = kDecodeReplayValueLimit * (denominator / static_cast<float>(key_end));
                for (size_t d = 0; d < kDecodeHeadVectors; ++d) {
                    const __m256 magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0F), numerator[d]);
                    const __m256 limit = _mm256_max_ps(magnitude, _mm256_set1_ps(normalized_limit));
                    replay |= _mm256_movemask_ps(_mm256_cmp_ps(peak[d], limit, _CMP_GT_OQ)) != 0;
                }
            }
        }
        if (replay) {
            AccumulateHead<KVElementFormat::kF32>(query + h * kFlashDecodeHeadDim, out, kFlashDecodeHeadDim,
                                                  scale, keys, values, stride, key_end);
            continue;
        }
        const __m256 norm = _mm256_set1_ps(denominator);
        for (size_t d = 0; d < kDecodeHeadVectors; ++d) {
            _mm256_storeu_ps(out + d * 8, _mm256_div_ps(numerator[d], norm));
        }
    }
}

template<size_t MaxSplits>
Status RunFlashDecode(const AttentionA32KernelArgs& args, const KVCacheReadBinding& read) noexcept {
    const size_t group_size = static_cast<size_t>(args.num_q_heads / args.num_kv_heads);
    const auto& storage = read.storage;
    for (size_t kv_head = 0; kv_head < static_cast<size_t>(args.num_kv_heads); ++kv_head) {
        const auto* keys = storage.key_data + kv_head * storage.head_stride_bytes;
        const auto* values = storage.value_data + kv_head * storage.head_stride_bytes;
        for (size_t i = 0; i < group_size; i += 2) {
            const size_t offset = (kv_head * group_size + i) * kFlashDecodeHeadDim;
            const auto* q = args.query + offset;
            auto* out = args.output + offset;
            if (group_size - i >= 2) {
                AccumulateFlashDecodeHeads<2, MaxSplits>(q, out, args.scale, keys, values, storage.token_stride_bytes, read.query_end);
            } else {
                AccumulateFlashDecodeHeads<1, MaxSplits>(q, out, args.scale, keys, values, storage.token_stride_bytes, read.query_end);
            }
        }
    }
    return Status::Ok();
}

} // namespace
} // namespace aethermind::cpu::detail
#endif
