#include "../common/approx_exp_avx2.h"
#include "../dot_product/dot_product_internal.h"
#include "../gemm/gemm_internal.h"
#include "aethermind/backend/cpu/kernels/common/simd_utils.h"
#include "aethermind/base/check.h"
#include "attention_a32_kv32_flash_avx2_internal.h"
#include "attention_avx2_internal.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace aethermind::cpu::detail {
namespace {

// NOLINTBEGIN(portability-simd-intrinsics)

// --- FlashAttention Prefill kernel ---

// A tile holds up to kFlashRows query rows of one KV group amplified
// by its GQA heads, capped at kMaxFlashEntries (row, head) entries.
// One KV block spans up to kFlashKVBlockTokens tokens. Value accumulation keeps
// kFlashGroupRows output chunks in registers across the whole block,
// so one V vector serves every entry of the group and each output chunk is
// written once per block.
constexpr size_t kFlashRows = 8;
constexpr size_t kFlashGroupRows = 4;
constexpr size_t kFlashKVBlockTokens = 64;
constexpr size_t kMaxFlashEntries = 32;
constexpr size_t kFlashQueryTileFloats = 32 * 1024 / sizeof(float);

using FAScores = float[kMaxFlashEntries * kFlashKVBlockTokens];

// One (query row, query head) pair with its online-softmax state. Entries
// are row-major, so the first one carries the smallest visibility end and
// the last one the largest.
struct FAEntry {
    const float* query{};
    float* output{};
    size_t end{};
    float maximum = kNegativeInfinity;
    float exp_sum = 0.0f;
};

// Each GEMM consumes one contiguous batch of query entries. A packed tile
// is one batch, while an oversized strided tile uses one batch per token.
// The tile also carries the entry count, head dimension and softmax scale
// its score stage needs.
struct FAQueryTile {
    const float* data;
    size_t entries_per_batch;
    size_t batch_stride;
    size_t entry_num;
    size_t head_dim;
    float scale;
};

__m256 ExponentiateEightScoreDeltas(__m256 delta) noexcept {
    // Subtracting the running maximum guarantees nonpositive or NaN deltas.
    const __m256 in_domain = _mm256_cmp_ps(delta, _mm256_set1_ps(kMinApproxExpNegativeInput), _CMP_GE_OQ);
    auto scalar_lanes = static_cast<unsigned>(_mm256_movemask_ps(in_domain)) ^ 0xffU;
    if (scalar_lanes == 0) {
        return ApproxExpNegativeAvx2(delta);
    }

    // Keep the same approximation on the other lanes when a group mixes
    // ordinary weights with underflow or non-finite inputs.
    alignas(32) float deltas[8], weights[8];
    _mm256_store_ps(deltas, delta);
    _mm256_store_ps(weights, ApproxExpNegativeAvx2(_mm256_and_ps(delta, in_domain)));
    while (scalar_lanes != 0) {
        const auto lane = std::countr_zero(scalar_lanes);
        weights[lane] = ::expf(deltas[lane]);
        scalar_lanes &= scalar_lanes - 1;
    }
    return _mm256_load_ps(weights);
}

float ExponentiateScoresAndSum(float* scores, size_t kv_num, float maximum,
                               bool use_approx_exp) noexcept {
    __m256 sum_lanes = _mm256_setzero_ps();
    size_t j = 0;
    if (use_approx_exp) {
        const __m256 maximum_lanes = _mm256_set1_ps(maximum);
        for (; j + 8 <= kv_num; j += 8) {
            const __m256 delta = _mm256_sub_ps(_mm256_loadu_ps(scores + j), maximum_lanes);
            const __m256 weights = ExponentiateEightScoreDeltas(delta);
            sum_lanes = _mm256_add_ps(sum_lanes, weights);
            _mm256_storeu_ps(scores + j, weights);
        }
    } else {
        // Preserve the evaluation order when the caller's FP controls disable approximation.
        for (size_t i = 0; i < kv_num; ++i) {
            scores[i] = ::expf(scores[i] - maximum);
        }

        for (; j + 8 <= kv_num; j += 8) {
            sum_lanes = _mm256_add_ps(sum_lanes, _mm256_loadu_ps(scores + j));
        }
    }

    float block_sum = HorizontalSumAvx2(sum_lanes);
    if (use_approx_exp && j < kv_num) {
        // Pad with zero deltas so inactive lanes stay in the approximation domain.
        const size_t tail_count = kv_num - j;
        alignas(32) float deltas[8]{};
        for (size_t lane = 0; lane < tail_count; ++lane) {
            deltas[lane] = scores[j + lane] - maximum;
        }

        _mm256_store_ps(deltas, ExponentiateEightScoreDeltas(_mm256_load_ps(deltas)));
        for (size_t lane = 0; lane < tail_count; ++lane) {
            block_sum += deltas[lane];
            scores[j + lane] = deltas[lane];
        }
    } else {
        for (; j < kv_num; ++j) {
            block_sum += scores[j];
        }
    }
    return block_sum;
}

// Updates the row's online-softmax state with one key block: raises the
// running maximum (rescaling the running exponential sum when it does),
// replaces the block's raw scores with their exp(score - maximum) weights in
// place, and accumulates the weights into that sum. Returns the rescale
// factor the block's value accumulation must apply to the already accumulated
// output. Non-finite scores propagate through this arithmetic like mainstream
// FlashAttention; no row is recomputed.
float UpdateOnlineSoftmaxState(float* scores, size_t kv_num,
                               FAEntry& entry, bool use_approx_exp) noexcept {
    // Lane-wise max over the key axis; a NaN score never wins a lane, which
    // matches the scalar `score > maximum` form.
    __m256 maximum_lanes = _mm256_set1_ps(kNegativeInfinity);
    size_t j = 0;
    for (; j + 8 <= kv_num; j += 8) {
        const __m256 score = _mm256_loadu_ps(scores + j);
        const __m256 higher = _mm256_cmp_ps(score, maximum_lanes, _CMP_GT_OQ);
        maximum_lanes = _mm256_blendv_ps(maximum_lanes, score, higher);
    }

    // Lanes never hold NaN, so the plain maxps reduction is exact here.
    float block_max = HorizontalMaxAvx2(maximum_lanes);
    for (; j < kv_num; ++j) {
        if (const float score = scores[j]; score > block_max) {
            block_max = score;
        }
    }

    float scale = 1.0f;
    if (block_max > entry.maximum) {
        if (entry.exp_sum != 0.0f) {
            scale = ::expf(entry.maximum - block_max);
            entry.exp_sum *= scale;
        }
        entry.maximum = block_max;
    }

    entry.exp_sum += ExponentiateScoresAndSum(scores, kv_num, entry.maximum, use_approx_exp);
    return scale;
}

// Applies one block's weights to a row's in-place output accumulation. The
// grouped tile path below keeps the same arithmetic but shares each V vector
// across kFlashGroupRows entries.
void AccumulateFlashAttentionOutputRow(const float* entry_scores,
                                       size_t kv_num,
                                       float* out_row,
                                       size_t head_dim,
                                       const std::byte* values,
                                       size_t token_stride,
                                       size_t kv_begin,
                                       float factor) noexcept {
    size_t d = 0;
    for (; d + 8 <= head_dim; d += 8) {
        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(out_row + d), _mm256_set1_ps(factor));
        for (size_t j = 0; j < kv_num; ++j) {
            const __m256 v = LoadEight<KVElementFormat::kF32>(
                    values + (kv_begin + j) * token_stride + d * sizeof(float));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(entry_scores[j]), v, acc);
        }
        _mm256_storeu_ps(out_row + d, acc);
    }

    for (; d < head_dim; ++d) {
        float sum = out_row[d] * factor;
        for (size_t j = 0; j < kv_num; ++j) {
            const float v = LoadScalar<KVElementFormat::kF32>(
                    values + (kv_begin + j) * token_stride + d * sizeof(float));
            sum = std::fma(entry_scores[j], v, sum);
        }
        out_row[d] = sum;
    }
}

// Runs one entry through its visible prefix of a block that crosses the
// causal diagonal: scores, softmax update, then the in-place output
// accumulation.
void AccumulateFlashAttentionPrefixBlock(FAEntry& entry,
                                         size_t head_dim,
                                         float scale,
                                         const std::byte* keys,
                                         const std::byte* values,
                                         size_t token_stride,
                                         size_t kv_begin,
                                         size_t kv_num,
                                         float* entry_scores,
                                         bool use_approx_exp) noexcept {
    for (size_t j = 0; j < kv_num; ++j) {
        const auto* key = reinterpret_cast<const float*>(keys + (kv_begin + j) * token_stride);
        entry_scores[j] = DotProductF32Avx2(entry.query, key, head_dim) * scale;
    }
    float factor = UpdateOnlineSoftmaxState(entry_scores, kv_num, entry, use_approx_exp);
    AccumulateFlashAttentionOutputRow(entry_scores, kv_num, entry.output, head_dim,
                                      values, token_stride, kv_begin, factor);
}

void NormalizeFlashAttentionRow(float* out_row, size_t head_dim, float exp_sum) noexcept {
    const __m256 norm = _mm256_set1_ps(exp_sum);
    size_t d = 0;
    for (; d + 8 <= head_dim; d += 8) {
        _mm256_storeu_ps(out_row + d, _mm256_div_ps(_mm256_loadu_ps(out_row + d), norm));
    }

    for (; d < head_dim; ++d) {
        out_row[d] /= exp_sum;
    }
}

void ComputeBlockScores(const FAQueryTile& query,
                        const std::byte* key_block,
                        size_t token_stride,
                        size_t kv_num,
                        FAScores& scores) noexcept {
    const auto dim = static_cast<int64_t>(query.head_dim);
    GemmArgs args{
            .rhs = key_block,
            .m = static_cast<int64_t>(query.entries_per_batch),
            .n = static_cast<int64_t>(kv_num),
            .k = dim,
            .lhs_m_stride = dim,
            .lhs_k_stride = 1,
            .rhs_k_stride = 1,
            .rhs_n_stride = static_cast<int64_t>(token_stride / sizeof(float)),
            .output_m_stride = kFlashKVBlockTokens,
            .output_n_stride = 1,
    };

    for (size_t batch = 0, i = 0; i < query.entry_num; ++batch, i += query.entries_per_batch) {
        args.lhs = reinterpret_cast<const std::byte*>(query.data + batch * query.batch_stride);
        args.output = reinterpret_cast<std::byte*>(scores + i * kFlashKVBlockTokens);
        RunGemmA32W32Avx2Fma(args);
    }

    const __m256 scale_lanes = _mm256_set1_ps(query.scale);
    for (size_t i = 0; i < query.entry_num; ++i) {
        float* const row = scores + i * kFlashKVBlockTokens;
        size_t j = 0;
        for (; j + 8 <= kv_num; j += 8) {
            const __m256 score = _mm256_load_ps(row + j);
            _mm256_store_ps(row + j, _mm256_mul_ps(score, scale_lanes));
        }

        for (; j < kv_num; ++j) {
            row[j] *= query.scale;
        }
    }
}

// Updates kFlashGroupRows outputs for Chunks consecutive 8-wide output chunks.
// One key iteration amortizes it's V loads and weight broadcasts across all
// chunks; every output element keeps the same ascending-key FMA order, so the
// chunk count changes scheduling only, not the arithmetic.
template<size_t Chunks>
void AccumulateFlashAttentionOutputChunks(FAEntry (&entries)[kMaxFlashEntries],
                                          size_t group_begin,
                                          size_t d,
                                          const float (&factor)[kMaxFlashEntries],
                                          const FAScores& scores,
                                          const std::byte* value_data,
                                          size_t token_stride,
                                          size_t kv_begin,
                                          size_t kv_num) noexcept {
    __m256 acc[kFlashGroupRows][Chunks];
    for (size_t g = 0; g < kFlashGroupRows; ++g) {
        const size_t i = group_begin + g;
        const __m256 factor_lanes = _mm256_set1_ps(factor[i]);
        for (size_t c = 0; c < Chunks; ++c) {
            acc[g][c] = _mm256_mul_ps(_mm256_loadu_ps(entries[i].output + d + 8 * c),
                                      factor_lanes);
        }
    }

    for (size_t j = 0; j < kv_num; ++j) {
        const std::byte* value = value_data + (kv_begin + j) * token_stride + d * sizeof(float);
        __m256 v[Chunks];
        for (size_t c = 0; c < Chunks; ++c) {
            v[c] = LoadEight<KVElementFormat::kF32>(value + c * 8 * sizeof(float));
        }

        for (size_t g = 0; g < kFlashGroupRows; ++g) {
            const __m256 weight = _mm256_set1_ps(scores[(group_begin + g) * kFlashKVBlockTokens + j]);
            for (size_t c = 0; c < Chunks; ++c) {
                acc[g][c] = _mm256_fmadd_ps(weight, v[c], acc[g][c]);
            }
        }
    }

    for (size_t g = 0; g < kFlashGroupRows; ++g) {
        for (size_t c = 0; c < Chunks; ++c) {
            _mm256_storeu_ps(entries[group_begin + g].output + d + 8 * c, acc[g][c]);
        }
    }
}

// One fully visible block for the whole tile: scores for every entry, then
// softmax and the grouped output accumulation.
void AccumulateFlashAttentionFullBlock(FAEntry (&entries)[kMaxFlashEntries],
                                       const FAQueryTile& query,
                                       const std::byte* key_data,
                                       const std::byte* value_data,
                                       size_t token_stride,
                                       size_t kv_begin,
                                       size_t kv_num,
                                       FAScores& scores,
                                       bool use_approx_exp) noexcept {
    ComputeBlockScores(query, key_data + kv_begin * token_stride,
                       token_stride, kv_num, scores);

    float factor[kMaxFlashEntries];
    for (size_t i = 0; i < query.entry_num; ++i) {
        factor[i] = UpdateOnlineSoftmaxState(scores + i * kFlashKVBlockTokens, kv_num,
                                             entries[i], use_approx_exp);
    }

    size_t entry_begin = 0;
    for (; entry_begin + kFlashGroupRows <= query.entry_num; entry_begin += kFlashGroupRows) {
        size_t d = 0;
        for (; d + 24 <= query.head_dim; d += 24) {
            AccumulateFlashAttentionOutputChunks<3>(
                    entries, entry_begin, d, factor, scores,
                    value_data, token_stride, kv_begin, kv_num);
        }

        for (; d + 16 <= query.head_dim; d += 16) {
            AccumulateFlashAttentionOutputChunks<2>(
                    entries, entry_begin, d, factor, scores,
                    value_data, token_stride, kv_begin, kv_num);
        }

        for (; d + 8 <= query.head_dim; d += 8) {
            AccumulateFlashAttentionOutputChunks<1>(
                    entries, entry_begin, d, factor, scores,
                    value_data, token_stride, kv_begin, kv_num);
        }

        for (size_t g = 0; g < kFlashGroupRows; ++g) {
            const size_t i = entry_begin + g;
            float* const out_row = entries[i].output;
            for (size_t t = d; t < query.head_dim; ++t) {
                float sum = out_row[t] * factor[i];
                for (size_t j = 0; j < kv_num; ++j) {
                    const float v = LoadScalar<KVElementFormat::kF32>(
                            value_data + (kv_begin + j) * token_stride + t * sizeof(float));
                    sum = std::fma(scores[i * kFlashKVBlockTokens + j], v, sum);
                }
                out_row[t] = sum;
            }
        }
    }

    for (size_t i = entry_begin; i < query.entry_num; ++i) {
        AccumulateFlashAttentionOutputRow(
                scores + i * kFlashKVBlockTokens, kv_num, entries[i].output,
                query.head_dim, value_data, token_stride, kv_begin, factor[i]);
    }
}

// One (row × head) tile. Blocks that cross the causal diagonal run entry by
// entry so masked keys never reach V.
void AccumulateFlashAttentionTile(FAEntry (&entries)[kMaxFlashEntries],
                                  size_t entry_num,
                                  size_t heads_per_row,
                                  size_t head_dim,
                                  size_t query_row_stride,
                                  float scale,
                                  const std::byte* keys,
                                  const std::byte* values,
                                  size_t token_stride_bytes,
                                  bool use_approx_exp) noexcept {
    AM_DCHECK(entry_num >= 1 && entry_num <= kMaxFlashEntries);
    // Row-major entries: the first one has the smallest visibility end.
    const size_t first_entry_end = entries[0].end;
    const size_t last_entry_end = entries[entry_num - 1].end;

    alignas(32) std::array<float, kFlashQueryTileFloats> query_tile; // NOLINT
    bool contiguous = heads_per_row == entry_num || query_row_stride == heads_per_row * head_dim;
    FAQueryTile query{.data = entries[0].query,
                      .entries_per_batch = contiguous ? entry_num : heads_per_row,
                      .batch_stride = query_row_stride,
                      .entry_num = entry_num,
                      .head_dim = head_dim,
                      .scale = scale};
    if (!contiguous && first_entry_end >= std::min(kFlashKVBlockTokens, last_entry_end) &&
        entry_num <= query_tile.size() / head_dim) {
        for (size_t i = 0; i < entry_num; ++i) {
            std::copy_n(entries[i].query, head_dim, query_tile.data() + i * head_dim);
        }
        query.data = query_tile.data();
        query.entries_per_batch = entry_num;
        query.batch_stride = 0;
    }

    alignas(32) FAScores scores;
    for (size_t i = 0; i < entry_num; ++i) {
        ClearHead(entries[i].output, head_dim);
    }

    for (size_t kv_begin = 0; kv_begin < last_entry_end;) {
        const size_t kv_num = std::min(kFlashKVBlockTokens, last_entry_end - kv_begin);
        if (kv_begin + kv_num <= first_entry_end) {
            AccumulateFlashAttentionFullBlock(
                    entries, query, keys, values,
                    token_stride_bytes, kv_begin, kv_num, scores, use_approx_exp);
        } else {
            for (size_t i = 0; i < entry_num; ++i) {
                const size_t kv_end = entries[i].end;
                if (kv_end <= kv_begin) {
                    continue;
                }
                AccumulateFlashAttentionPrefixBlock(
                        entries[i], head_dim, scale, keys, values,
                        token_stride_bytes, kv_begin, std::min(kv_num, kv_end - kv_begin),
                        scores, use_approx_exp);
            }
        }
        kv_begin += kv_num;
    }

    for (size_t i = 0; i < entry_num; ++i) {
        NormalizeFlashAttentionRow(entries[i].output, head_dim, entries[i].exp_sum);
    }
}

// --- Split Flash Decode kernel ---

// Budget for two heads, each with a numerator and a peak component per split.
constexpr size_t kDecodeScratchFloatsPerSplit = (64 * 1024) / (kMaxDecodeSplits * sizeof(float));
constexpr size_t kDecodeBlockKeys = 64;
constexpr size_t kTargetDecodeSplitKeys = 256;
// Same magnitude threshold as the online Prefill kernel.
constexpr float kDecodeReplayValueLimit = 1e-5 / std::numeric_limits<float>::epsilon();

struct DecodePartial {
    float maximum = kNegativeInfinity;
    float denominator = 0.0F;
    float* numerator = nullptr;
    float* peak = nullptr;
    bool rescaled = false;
    bool replay = false;
};

template<size_t Heads>
void AccumulateDecodeSplit(const float* query, size_t head_dim, float scale,
                           const std::byte* keys, const std::byte* values,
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
                const auto dot = DotPair<KVElementFormat::kF32>(query, query + head_dim, key, head_dim);
                scores[0][j] = dot.first * scale;
                scores[1][j] = dot.second * scale;
            } else {
                scores[0][j] = Dot<KVElementFormat::kF32>(query, key, head_dim) * scale;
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
                for (size_t d = 0; d < head_dim; ++d) {
                    partial.numerator[d] *= factor;
                }
                partial.rescaled = true;
            }
            partial.maximum = maximum[h];
        }
        const __m256 sign = _mm256_set1_ps(-0.0F);
        const __m256 value_limit = _mm256_set1_ps(kDecodeReplayValueLimit);
        __m256 invalid_value = _mm256_setzero_ps();
        bool invalid_tail = false;
        for (size_t j = 0; j < count; ++j) {
            float weights[Heads];
            __m256 vector_weights[Heads];
            for (size_t h = 0; h < Heads; ++h) {
                auto& partial = partials[h];
                const float weight = partial.replay ? 0.0F : ::expf(scores[h][j] - partial.maximum);
                partial.denominator += weight;
                weights[h] = weight;
                vector_weights[h] = _mm256_set1_ps(weight);
            }
            const auto* value = values + (begin + j) * stride;
            size_t d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                const __m256 v = LoadEight<KVElementFormat::kF32>(value + d * sizeof(float));
                const __m256 magnitude = _mm256_andnot_ps(sign, v);
                invalid_value = _mm256_or_ps(invalid_value, _mm256_cmp_ps(magnitude, value_limit, _CMP_NLE_UQ));
                for (size_t h = 0; h < Heads; ++h) {
                    auto& partial = partials[h];
                    auto* dst = partial.numerator + d;
                    auto* peak = partial.peak + d;
                    const __m256 sum = _mm256_add_ps(_mm256_loadu_ps(dst), _mm256_mul_ps(vector_weights[h], v));
                    _mm256_storeu_ps(dst, sum);
                    _mm256_storeu_ps(peak, _mm256_max_ps(_mm256_loadu_ps(peak), _mm256_andnot_ps(sign, sum)));
                }
            }
            for (; d < head_dim; ++d) {
                const float v = LoadScalar<KVElementFormat::kF32>(value + d * sizeof(float));
                invalid_tail |= !(::fabsf(v) <= kDecodeReplayValueLimit);
                for (size_t h = 0; h < Heads; ++h) {
                    auto& partial = partials[h];
                    auto& sum = partial.numerator[d];
                    sum += weights[h] * v;
                    partial.peak[d] = std::max(partial.peak[d], ::fabsf(sum));
                }
            }
        }
        if (invalid_tail || _mm256_movemask_ps(invalid_value)) {
            for (auto& partial: partials) {
                partial.replay = true;
            }
            return;
        }
        begin += count;
    }
}

template<size_t Heads, size_t MaxSplits>
void AccumulateFlashDecodeHeads(const float* query, float* output, size_t head_dim, float scale, const std::byte* keys,
                                const std::byte* values, size_t stride, size_t key_end) noexcept {
    std::array<std::array<DecodePartial, Heads>, MaxSplits> splits;
    alignas(32) float scratch[kDecodeScratchFloatsPerSplit * MaxSplits];
    float* next = scratch;
    const size_t split_size = MaxSplits == 1 ? key_end : std::max(kTargetDecodeSplitKeys, (key_end - 1) / MaxSplits + 1);
    size_t count = 0;
    for (size_t begin = 0; begin < key_end;) {
        const size_t tokens = std::min(split_size, key_end - begin);
        for (auto& partial: splits[count]) {
            partial.numerator = next;
            partial.peak = next + head_dim;
            ClearHead(next, 2 * head_dim);
            next += 2 * head_dim;
        }
        AccumulateDecodeSplit(query, head_dim, scale, keys + begin * stride, values + begin * stride,
                              stride, tokens, splits[count]);
        ++count;
        begin += tokens;
    }
    for (size_t h = 0; h < Heads; ++h) {
        auto* out = output + h * head_dim;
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
        if (!replay) {
            const __m256 sign = _mm256_set1_ps(-0.0F);
            // Reuse the first split's peak array for the running merge peaks.
            auto* peak = splits[0][h].peak;
            ClearHead(out, head_dim);
            for (size_t c = 0; c < count; ++c) {
                const auto& partial = splits[c][h];
                const float weight = ::expf(partial.maximum - maximum);
                denominator += weight * partial.denominator;
                const __m256 weights = _mm256_set1_ps(weight);
                size_t d = 0;
                for (; d + 8 <= head_dim; d += 8) {
                    const __m256 sum = _mm256_add_ps(_mm256_loadu_ps(out + d),
                                                     _mm256_mul_ps(weights, _mm256_loadu_ps(partial.numerator + d)));
                    const __m256 largest = _mm256_max_ps(_mm256_loadu_ps(peak + d), _mm256_loadu_ps(partial.peak + d));
                    _mm256_storeu_ps(out + d, sum);
                    _mm256_storeu_ps(peak + d, _mm256_max_ps(largest, _mm256_andnot_ps(sign, sum)));
                }
                for (; d < head_dim; ++d) {
                    out[d] += weight * partial.numerator[d];
                    peak[d] = std::max({peak[d], partial.peak[d], ::fabsf(out[d])});
                }
            }
            if (reordered) {
                // Keep peaks before rescaling and during the merge. Large
                // partials can cancel after regrouping even with small V.
                // A small softmax denominator amplifies the residual error.
                const float normalized_limit = kDecodeReplayValueLimit * (denominator / static_cast<float>(key_end));
                size_t d = 0;
                for (; d + 8 <= head_dim; d += 8) {
                    const __m256 magnitude = _mm256_andnot_ps(sign, _mm256_loadu_ps(out + d));
                    const __m256 limit = _mm256_max_ps(magnitude, _mm256_set1_ps(normalized_limit));
                    replay |= _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(peak + d), limit, _CMP_GT_OQ)) != 0;
                }
                for (; d < head_dim; ++d) {
                    replay |= peak[d] > std::max(::fabsf(out[d]), normalized_limit);
                }
            }
        }
        if (replay) {
            AccumulateHead<KVElementFormat::kF32>(query + h * head_dim, out, head_dim,
                                                  scale, keys, values, stride, key_end);
            continue;
        }
        for (size_t d = 0; d < head_dim; ++d) {
            out[d] /= denominator;
        }
    }
}

// NOLINTEND(portability-simd-intrinsics)

} // namespace

bool UseFlashDecode(const AttentionA32KernelArgs& args,
                    const KVCacheReadBinding& read) noexcept {
    return HasVectorWidth(args) && UseGroupedDecode(args, read) &&
           static_cast<size_t>(args.head_dim) <= kDecodeScratchFloatsPerSplit / 4;
}

// --- FlashAttention Prefill driver ---
Status RunFlashAttentionF32Avx2(const AttentionA32KernelArgs& args,
                                const KVCacheReadBinding& read) noexcept {
    AM_DCHECK(args.seq_len >= 2 && HasVectorWidth(args));
    constexpr unsigned fp_control_mask = _MM_ROUND_MASK | _MM_MASK_MASK | _MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK;
    const bool use_approx_exp = (_mm_getcsr() & fp_control_mask) == (_MM_ROUND_NEAREST | _MM_MASK_MASK);
    const auto seq_len = static_cast<size_t>(args.seq_len);
    const auto head_dim = static_cast<size_t>(args.head_dim);
    const auto num_kv_heads = static_cast<size_t>(args.num_kv_heads);
    const auto query_row_stride = static_cast<size_t>(args.query_row_stride);
    const auto output_row_stride = static_cast<size_t>(args.output_row_stride);
    const auto group_size = static_cast<size_t>(args.num_q_heads / args.num_kv_heads);
    const auto& kv_storage = read.storage;

    // Group rows and heads that read the same K/V storage.
    const size_t rows_per_tile = std::min(
            kFlashRows,
            std::max<size_t>(1, kMaxFlashEntries / group_size));
    for (size_t row0 = 0; row0 < seq_len; row0 += rows_per_tile) {
        const size_t rows = std::min(rows_per_tile, seq_len - row0);
        const size_t heads_per_tile = std::min(group_size, kMaxFlashEntries / rows);
        const size_t row_base = read.query_begin + row0;
        for (size_t kv_head = 0; kv_head < num_kv_heads; ++kv_head) {
            const auto* keys = kv_storage.key_data + kv_head * kv_storage.head_stride_bytes;
            const auto* values = kv_storage.value_data + kv_head * kv_storage.head_stride_bytes;
            for (size_t head0 = 0; head0 < group_size; head0 += heads_per_tile) {
                const size_t heads_per_row = std::min(heads_per_tile, group_size - head0);
                FAEntry entries[kMaxFlashEntries];
                size_t entry_num = 0;
                for (size_t r = 0; r < rows; ++r) {
                    const auto q_head = (kv_head * group_size + head0) * head_dim;
                    const auto row_end = row_base + r + 1;
                    for (size_t h = 0; h < heads_per_row; ++h) {
                        entries[entry_num++] = {
                                args.query + (row0 + r) * query_row_stride + q_head + h * head_dim,
                                args.output + (row0 + r) * output_row_stride + q_head + h * head_dim,
                                row_end};
                    }
                }
                AccumulateFlashAttentionTile(
                        entries, entry_num,
                        heads_per_row, head_dim, query_row_stride, args.scale,
                        keys, values, kv_storage.token_stride_bytes,
                        use_approx_exp);
            }
        }
    }
    return Status::Ok();
}

template<size_t MaxSplits>
Status RunFlashDecode(const AttentionA32KernelArgs& args, const KVCacheReadBinding& read) noexcept {
    if (!UseFlashDecode(args, read)) {
        return RunAttentionF32TwoPassAvx2(args, read);
    }

    const auto group_size = static_cast<size_t>(args.num_q_heads / args.num_kv_heads);
    const auto head_dim = static_cast<size_t>(args.head_dim);
    const auto& storage = read.storage;
    for (size_t kv_head = 0; kv_head < static_cast<size_t>(args.num_kv_heads); ++kv_head) {
        const auto* keys = storage.key_data + kv_head * storage.head_stride_bytes;
        const auto* values = storage.value_data + kv_head * storage.head_stride_bytes;
        for (size_t i = 0; i < group_size; i += 2) {
            const size_t offset = (kv_head * group_size + i) * head_dim;
            const auto* q = args.query + offset;
            auto* out = args.output + offset;
            if (group_size - i >= 2) {
                AccumulateFlashDecodeHeads<2, MaxSplits>(q, out, head_dim, args.scale, keys, values, storage.token_stride_bytes, read.query_end);
            } else {
                AccumulateFlashDecodeHeads<1, MaxSplits>(q, out, head_dim, args.scale, keys, values, storage.token_stride_bytes, read.query_end);
            }
        }
    }
    return Status::Ok();
}

template Status RunFlashDecode<1>(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;
template Status RunFlashDecode<kMaxDecodeSplits>(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;

} // namespace aethermind::cpu::detail
