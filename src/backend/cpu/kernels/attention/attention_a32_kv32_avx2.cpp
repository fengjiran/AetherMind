#include "attention_a32_kv32_cached_prefill_avx2_internal.h"
#include "attention_a32_kv32_flash_avx2_internal.h"
#include "attention_avx2_internal.h"

#include <array>

namespace aethermind::cpu::detail {
namespace {

constexpr size_t kOnlineHeadDim = 64;
constexpr size_t kMaxDecodeSplits = 8;

bool UseFlashDecode(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;

[[maybe_unused]] Status RunFlashAttentionF32Avx2(
        const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;

template<size_t MaxSplits>
Status RunFlashDecode(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;

} // namespace

Status RunAttentionF32Avx2(const AttentionA32KernelArgs& args,
                           const KVCacheReadBinding& read) noexcept {
#if defined(AETHERMIND_EXPERIMENTAL_ONLINE_DECODE)
    if (UseFlashDecode(args, read)) {
        return RunFlashDecode<1>(args, read);
    }
#elif defined(AETHERMIND_EXPERIMENTAL_SPLIT_DECODE)
    if (UseFlashDecode(args, read)) {
        return RunFlashDecode<kMaxDecodeSplits>(args, read);
    }
#endif
#if defined(AETHERMIND_EXPERIMENTAL_CACHED_PREFILL)
    if (args.seq_len >= kMinPairedPrefillRows && args.head_dim == kCachedHeadDim && HasVectorWidth(args)) {
        return RunPairedPrefill<KVElementFormat::kF32, false, AccumulateCachedPrefillPair>(args, read);
    }
#endif
#if defined(AETHERMIND_EXPERIMENTAL_ONLINE_PREFILL)
    if (args.seq_len >= kMinPairedPrefillRows && args.head_dim == kOnlineHeadDim && HasVectorWidth(args)) {
        return RunFlashAttentionF32Avx2(args, read);
    }
#endif
    return RunAttentionF32TwoPassAvx2(args, read);
}

Status RunAttentionF32TwoPassAvx2(const AttentionA32KernelArgs& args,
                                  const KVCacheReadBinding& read) noexcept {
    if (!HasVectorWidth(args)) {
        return RunAttentionF32Reference(args, read);
    }

    if (UseGroupedDecode(args, read)) {
        return RunGroupedDecode<KVElementFormat::kF32>(args, read);
    }

    if (args.seq_len >= kMinPairedPrefillRows) {
        return RunPairedPrefill<KVElementFormat::kF32>(args, read);
    }
    return RunPerHeadTwoPass<KVElementFormat::kF32>(args, read);
}

namespace {

// --- Online softmax Prefill kernel ---

constexpr size_t kOnlineBlockKeys = 64;
constexpr float kOnlineReplayLimit = 1e-5 / std::numeric_limits<float>::epsilon();

struct OnlinePrefillRow {
    float scores[kOnlineBlockKeys]{};
    __m256 numerator[kOnlineHeadDim / 8]{};
    __m256 peak{};
    float maximum = kNegativeInfinity;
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
            AccumulateHead<KVElementFormat::kF32>(query, output, kOnlineHeadDim, scale, keys, values, stride, end);
            return;
        }
        for (size_t i = 0; i < kOnlineHeadDim / 8; ++i) {
            _mm256_storeu_ps(output + i * 8, _mm256_div_ps(numerator[i], _mm256_set1_ps(denominator)));
        }
    }
};

// Only pass a partner when it sees the token and still needs the online sum.
void AddOnlineToken(OnlinePrefillRow& row, OnlinePrefillRow* partner, size_t slot,
                    const std::byte* value) noexcept {
    const __m256 w1 = row.Weight(slot);
    const __m256 w0 = partner ? partner->Weight(slot) : _mm256_setzero_ps();
    __m256 invalid = _mm256_setzero_ps();
    for (size_t i = 0; i < kOnlineHeadDim / 8; ++i) {
        const __m256 v = LoadEight<KVElementFormat::kF32>(value + i * 8 * sizeof(float));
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
        HeadPair block_max{kNegativeInfinity, kNegativeInfinity};
        for (size_t j = 0; j < count0; ++j) {
            const auto dot = DotPair<KVElementFormat::kF32>(q0, q1, keys + (begin + j) * stride, kOnlineHeadDim);
            first.SaveScore(j, dot.first * scale, block_max.first);
            second.SaveScore(j, dot.second * scale, block_max.second);
        }
        if (count1 > count0) {
            const float dot = Dot<KVElementFormat::kF32>(q1, keys + end0 * stride, kOnlineHeadDim);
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

Status RunFlashAttentionF32Avx2(const AttentionA32KernelArgs& args,
                                const KVCacheReadBinding& read) noexcept {
    return RunPairedPrefill<KVElementFormat::kF32, false, AccumulateOnlinePrefillPair<true>>(args, read);
}

// --- Split Flash Decode kernel ---

constexpr size_t kFlashDecodeHeadDim = 64;
constexpr size_t kDecodeHeadVectors = kFlashDecodeHeadDim / 8;
constexpr size_t kDecodeBlockKeys = 64;
constexpr size_t kTargetDecodeSplitKeys = 256;
// Same magnitude threshold as the online Prefill kernel.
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

// Direct compute entries for tests and benchmarks.

Status RunOnlinePrefillAvx2(const AttentionA32KernelArgs& args,
                            const KVCacheReadBinding& read) noexcept {
    if (args.head_dim != kOnlineHeadDim || args.seq_len < 2 || !HasVectorWidth(args)) {
        return RunAttentionF32TwoPassAvx2(args, read);
    }
    return RunPairedPrefill<KVElementFormat::kF32, false,
                            AccumulateOnlinePrefillPair<false>>(args, read);
}

Status RunAttentionF32CachedPrefillAvx2(const AttentionA32KernelArgs& args,
                                        const KVCacheReadBinding& read) noexcept {
    if (args.head_dim != kCachedHeadDim || args.seq_len < 2 || !HasVectorWidth(args)) {
        return RunAttentionF32TwoPassAvx2(args, read);
    }
    return RunPairedPrefill<KVElementFormat::kF32, false,
                            AccumulateCachedPrefillPair>(args, read);
}

Status RunAttentionF32OnlineDecodeAvx2(const AttentionA32KernelArgs& args,
                                       const KVCacheReadBinding& read) noexcept {
    if (!UseFlashDecode(args, read)) {
        return RunAttentionF32TwoPassAvx2(args, read);
    }
    return RunFlashDecode<1>(args, read);
}

Status RunAttentionF32SplitDecodeAvx2(const AttentionA32KernelArgs& args,
                                      const KVCacheReadBinding& read) noexcept {
    if (!UseFlashDecode(args, read)) {
        return RunAttentionF32TwoPassAvx2(args, read);
    }
    return RunFlashDecode<kMaxDecodeSplits>(args, read);
}

} // namespace aethermind::cpu::detail
