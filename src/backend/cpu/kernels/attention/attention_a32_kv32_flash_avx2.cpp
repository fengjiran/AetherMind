#include "aethermind/base/check.h"
#include "attention_a32_kv32_flash_avx2_internal.h"
#include "attention_avx2_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace aethermind::cpu::detail {
namespace {

// NOLINTBEGIN(portability-simd-intrinsics)

// --- FlashAttention Prefill kernel ---

// A tile holds up to kFlashPrefillRows query rows of one KV group amplified
// by its GQA heads, capped at kMaxFlashPrefillEntries (row, head) entries.
// One key block spans kFlashPrefillBlockKeys keys; value accumulation keeps
// kFlashPrefillGroupRows output chunks in registers across the whole block,
// so one V vector serves every entry of the group and each output chunk is
// written once per block.
constexpr size_t kFlashPrefillRows = 8;
constexpr size_t kFlashPrefillGroupRows = 4;
constexpr size_t kFlashPrefillBlockKeys = 64;
constexpr size_t kMaxFlashPrefillEntries = 32;
constexpr float kFlashPrefillReplayLimit = 1e-5 / std::numeric_limits<float>::epsilon();

// One (query row, query head) pair. Entries are row-major, so the first one
// carries the smallest visibility end and the last one the largest.
struct FlashPrefillEntry {
    const float* query{};
    float* output{};
    size_t end{};
};

struct FlashPrefillRowState {
    alignas(32) __m256 peak{};
    float tail_peak = 0.0f;
    float maximum = kNegativeInfinity;
    float denominator = 0.0f;
    float factor = 1.0f;
    bool rescaled = false;
    bool replay = false;
};

// Merges one key block into the row's online-softmax state. Both passes keep
// ascending key order; the factor rescales the already accumulated output
// when the block raises the running maximum.
void BeginFlashPrefillBlock(float* scores, size_t count, FlashPrefillRowState& state) noexcept {
    float block_max = kNegativeInfinity;
    for (size_t j = 0; j < count; ++j) {
        float score = scores[j];
        if (!__builtin_isfinite(score)) {
            state.replay = true;
            // Keep the traversal usable; the row is recomputed by two-pass.
            score = 0.0F;
        }
        scores[j] = score;
        if (score > block_max) {
            block_max = score;
        }
    }
    state.factor = 1.0F;
    if (block_max > state.maximum) {
        if (state.denominator != 0.0F) {
            state.factor = ::expf(state.maximum - block_max);
            state.denominator *= state.factor;
            state.rescaled = true;
        }
        state.maximum = block_max;
    }
    for (size_t j = 0; j < count; ++j) {
        const float weight = ::expf(scores[j] - state.maximum);
        scores[j] = weight;
        state.denominator += weight;
    }
}

// One key's scaled scores for the whole tile. The key vector is loaded once
// per 8-wide chunk and reused across entries; products are added in ascending
// (chunk, lane) order, matching the single-row Dot reduction.
void ScoreFlashPrefillKey(const FlashPrefillEntry* entries, size_t entry_count,
                          const std::byte* key, size_t head_dim, float scale,
                          float* entry_scores) noexcept {
    float sums[kMaxFlashPrefillEntries];
    for (size_t e = 0; e < entry_count; ++e) {
        sums[e] = 0.0F;
    }
    size_t d = 0;
    for (; d + 8 <= head_dim; d += 8) {
        const __m256 k = LoadEight<KVElementFormat::kF32>(key + d * sizeof(float));
        for (size_t e = 0; e < entry_count; ++e) {
            float products[8];
            _mm256_storeu_ps(products, _mm256_mul_ps(_mm256_loadu_ps(entries[e].query + d), k));
            for (float product: products) {
                sums[e] += product;
            }
        }
    }
    for (; d < head_dim; ++d) {
        const float k = LoadScalar<KVElementFormat::kF32>(key + d * sizeof(float));
        for (size_t e = 0; e < entry_count; ++e) {
            sums[e] += entries[e].query[d] * k;
        }
    }
    for (size_t e = 0; e < entry_count; ++e) {
        entry_scores[e] = sums[e] * scale;
    }
}

// Applies one block's weights to a row's in-place output accumulation. The
// grouped tile path below keeps the same arithmetic but shares each V vector
// across kFlashPrefillGroupRows entries.
void AddFlashPrefillBlockValues(const float* entry_scores, size_t count, float* out_row,
                                size_t head_dim, const std::byte* values, size_t token_stride,
                                size_t begin, FlashPrefillRowState& state) noexcept {
    const __m256 limit = _mm256_set1_ps(kFlashPrefillReplayLimit);
    const __m256 sign = _mm256_set1_ps(-0.0F);
    size_t d = 0;
    for (; d + 8 <= head_dim; d += 8) {
        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(out_row + d), _mm256_set1_ps(state.factor));
        __m256 peak = state.peak;
        __m256 invalid = _mm256_setzero_ps();
        for (size_t j = 0; j < count; ++j) {
            const __m256 v = LoadEight<KVElementFormat::kF32>(values + (begin + j) * token_stride + d * sizeof(float));
            invalid = _mm256_or_ps(invalid, _mm256_cmp_ps(_mm256_andnot_ps(sign, v), limit, _CMP_NLE_UQ));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_set1_ps(entry_scores[j]), v));
            peak = _mm256_max_ps(peak, _mm256_andnot_ps(sign, acc));
        }
        _mm256_storeu_ps(out_row + d, acc);
        state.peak = peak;
        state.replay |= _mm256_movemask_ps(invalid) != 0;
    }
    for (; d < head_dim; ++d) {
        float sum = out_row[d] * state.factor;
        for (size_t j = 0; j < count; ++j) {
            const float v = LoadScalar<KVElementFormat::kF32>(values + (begin + j) * token_stride + d * sizeof(float));
            state.replay |= !(::fabsf(v) <= kFlashPrefillReplayLimit);
            sum += entry_scores[j] * v;
            state.tail_peak = std::max(state.tail_peak, ::fabsf(sum));
        }
        out_row[d] = sum;
    }
}

// Runs a single entry through one block: scores, softmax update, then the
// in-place output accumulation.
void AccumulateFlashPrefillEntryBlock(const FlashPrefillEntry& entry, size_t head_dim,
                                      float scale, const std::byte* keys, const std::byte* values,
                                      size_t token_stride, size_t begin, size_t count,
                                      float* entry_scores, FlashPrefillRowState& state) noexcept {
    for (size_t j = 0; j < count; ++j) {
        entry_scores[j] = Dot<KVElementFormat::kF32>(entry.query, keys + (begin + j) * token_stride, head_dim) * scale;
    }
    BeginFlashPrefillBlock(entry_scores, count, state);
    AddFlashPrefillBlockValues(entry_scores, count, entry.output, head_dim, values, token_stride,
                               begin, state);
}

void FinishFlashPrefillRow(const float* query_row, float* out_row, size_t head_dim, float scale,
                           const std::byte* keys, const std::byte* values, size_t token_stride,
                           size_t end, FlashPrefillRowState& state) noexcept {
    if (state.replay ||
        (state.rescaled &&
         (state.tail_peak > kFlashPrefillReplayLimit ||
          _mm256_movemask_ps(_mm256_cmp_ps(state.peak, _mm256_set1_ps(kFlashPrefillReplayLimit), _CMP_GT_OQ))))) {
        AccumulateHead<KVElementFormat::kF32>(query_row, out_row, head_dim, scale, keys, values, token_stride, end);
        return;
    }
    const __m256 norm = _mm256_set1_ps(state.denominator);
    size_t d = 0;
    for (; d + 8 <= head_dim; d += 8) {
        _mm256_storeu_ps(out_row + d, _mm256_div_ps(_mm256_loadu_ps(out_row + d), norm));
    }
    for (; d < head_dim; ++d) {
        out_row[d] /= state.denominator;
    }
}

// One (row × head) tile. Full blocks share each key load across all entries
// and accumulate values in four-entry register groups; only trailing blocks
// are partially visible, so they run entry by entry and masked keys never
// reach V.
void AccumulateFlashPrefillTile(const FlashPrefillEntry* entries, size_t entry_count,
                                size_t head_dim, float scale,
                                const std::byte* keys, const std::byte* values,
                                size_t token_stride) noexcept {
    // Row-major entries: the first one has the smallest visibility end.
    const size_t first_end = entries[0].end;
    const size_t last_end = entries[entry_count - 1].end;
    alignas(32) float scores[kMaxFlashPrefillEntries][kFlashPrefillBlockKeys];
    FlashPrefillRowState state[kMaxFlashPrefillEntries];
    for (size_t e = 0; e < entry_count; ++e) {
        ClearHead(entries[e].output, head_dim);
    }

    const __m256 limit = _mm256_set1_ps(kFlashPrefillReplayLimit);
    const __m256 sign = _mm256_set1_ps(-0.0F);
    float key_scores[kMaxFlashPrefillEntries];

    for (size_t begin = 0; begin < last_end;) {
        const size_t count = std::min(kFlashPrefillBlockKeys, last_end - begin);
        if (begin + count <= first_end) {
            for (size_t j = 0; j < count; ++j) {
                ScoreFlashPrefillKey(entries, entry_count, keys + (begin + j) * token_stride,
                                     head_dim, scale, key_scores);
                for (size_t e = 0; e < entry_count; ++e) {
                    scores[e][j] = key_scores[e];
                }
            }
            for (size_t e = 0; e < entry_count; ++e) {
                BeginFlashPrefillBlock(scores[e], count, state[e]);
            }

            size_t group_begin = 0;
            for (; group_begin + kFlashPrefillGroupRows <= entry_count; group_begin += kFlashPrefillGroupRows) {
                size_t d = 0;
                for (; d + 8 <= head_dim; d += 8) {
                    __m256 acc[kFlashPrefillGroupRows];
                    __m256 peak[kFlashPrefillGroupRows];
                    for (size_t g = 0; g < kFlashPrefillGroupRows; ++g) {
                        const size_t e = group_begin + g;
                        acc[g] = _mm256_mul_ps(_mm256_loadu_ps(entries[e].output + d),
                                               _mm256_set1_ps(state[e].factor));
                        peak[g] = state[e].peak;
                    }
                    __m256 invalid = _mm256_setzero_ps();
                    for (size_t j = 0; j < count; ++j) {
                        const __m256 v = LoadEight<KVElementFormat::kF32>(
                                values + (begin + j) * token_stride + d * sizeof(float));
                        invalid = _mm256_or_ps(invalid, _mm256_cmp_ps(_mm256_andnot_ps(sign, v), limit, _CMP_NLE_UQ));
                        for (size_t g = 0; g < kFlashPrefillGroupRows; ++g) {
                            const size_t e = group_begin + g;
                            acc[g] = _mm256_add_ps(acc[g], _mm256_mul_ps(_mm256_set1_ps(scores[e][j]), v));
                            peak[g] = _mm256_max_ps(peak[g], _mm256_andnot_ps(sign, acc[g]));
                        }
                    }
                    for (size_t g = 0; g < kFlashPrefillGroupRows; ++g) {
                        const size_t e = group_begin + g;
                        _mm256_storeu_ps(entries[e].output + d, acc[g]);
                        state[e].peak = peak[g];
                    }
                    if (_mm256_movemask_ps(invalid)) {
                        for (size_t e = 0; e < entry_count; ++e) {
                            state[e].replay = true;
                        }
                    }
                }

                for (size_t g = 0; g < kFlashPrefillGroupRows; ++g) {
                    const size_t e = group_begin + g;
                    float* const out_row = entries[e].output;
                    for (size_t t = d; t < head_dim; ++t) {
                        float sum = out_row[t] * state[e].factor;
                        for (size_t j = 0; j < count; ++j) {
                            const float v = LoadScalar<KVElementFormat::kF32>(
                                    values + (begin + j) * token_stride + t * sizeof(float));
                            state[e].replay |= !(::fabsf(v) <= kFlashPrefillReplayLimit);
                            sum += scores[e][j] * v;
                            state[e].tail_peak = std::max(state[e].tail_peak, ::fabsf(sum));
                        }
                        out_row[t] = sum;
                    }
                }
            }
            for (size_t e = group_begin; e < entry_count; ++e) {
                AddFlashPrefillBlockValues(scores[e], count, entries[e].output, head_dim,
                                           values, token_stride, begin, state[e]);
            }
        } else {
            for (size_t e = 0; e < entry_count; ++e) {
                const size_t end = entries[e].end;
                if (end <= begin) {
                    continue;
                }
                AccumulateFlashPrefillEntryBlock(entries[e], head_dim, scale, keys, values,
                                                 token_stride, begin, std::min(count, end - begin),
                                                 scores[e], state[e]);
            }
        }
        begin += count;
    }

    for (size_t e = 0; e < entry_count; ++e) {
        FinishFlashPrefillRow(entries[e].query, entries[e].output, head_dim, scale,
                              keys, values, token_stride, entries[e].end, state[e]);
    }
}

// --- FlashAttention Prefill driver ---

template<typename Args>
Status RunFlashPrefill(const Args& args, const KVCacheReadBinding& read) noexcept {
    const auto seq_len = static_cast<size_t>(args.seq_len);
    const auto head_dim = static_cast<size_t>(args.head_dim);
    const auto num_kv_heads = static_cast<size_t>(args.num_kv_heads);
    const auto query_row_stride = static_cast<size_t>(args.query_row_stride);
    const auto output_row_stride = static_cast<size_t>(args.output_row_stride);
    const auto group_size = static_cast<size_t>(args.num_q_heads / args.num_kv_heads);
    const auto& kv_storage = read.storage;

    // Share every K/V load across up to kMaxFlashPrefillEntries row/head
    // entries of the same KV group.
    const size_t rows_per_tile = std::min(
            kFlashPrefillRows,
            std::max<size_t>(1, kMaxFlashPrefillEntries / group_size));
    for (size_t row0 = 0; row0 < seq_len; row0 += rows_per_tile) {
        const size_t rows = std::min(rows_per_tile, seq_len - row0);
        const size_t heads_per_tile = std::min(group_size, kMaxFlashPrefillEntries / rows);
        const size_t row_base = static_cast<size_t>(read.query_begin) + row0;
        for (size_t kv_head = 0; kv_head < num_kv_heads; ++kv_head) {
            const auto* keys = kv_storage.key_data + kv_head * kv_storage.head_stride_bytes;
            const auto* values = kv_storage.value_data + kv_head * kv_storage.head_stride_bytes;
            for (size_t head0 = 0; head0 < group_size; head0 += heads_per_tile) {
                const size_t heads = std::min(heads_per_tile, group_size - head0);
                FlashPrefillEntry entries[kMaxFlashPrefillEntries];
                size_t entry_count = 0;
                for (size_t r = 0; r < rows; ++r) {
                    const size_t q_head = (kv_head * group_size + head0) * head_dim;
                    for (size_t h = 0; h < heads; ++h) {
                        entries[entry_count++] = {
                                args.query + (row0 + r) * query_row_stride + q_head + h * head_dim,
                                args.output + (row0 + r) * output_row_stride + q_head + h * head_dim,
                                row_base + r + 1};
                    }
                }
                AccumulateFlashPrefillTile(entries, entry_count, head_dim, args.scale,
                                           keys, values, kv_storage.token_stride_bytes);
            }
        }
    }
    return Status::Ok();
}

// --- Split Flash Decode kernel ---

// Budget for two heads, each with a numerator and a peak component per split.
constexpr size_t kDecodeScratchFloatsPerSplit = (64 * 1024) / (kMaxDecodeSplits * sizeof(float));
constexpr size_t kDecodeBlockKeys = 64;
constexpr size_t kTargetDecodeSplitKeys = 256;
// Same magnitude threshold as the online Prefill kernel.
constexpr float kDecodeReplayValueLimit = static_cast<float>(1e-5 / std::numeric_limits<float>::epsilon());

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

// --- Cached-score Prefill kernel ---

constexpr size_t kCachedHeadDim = 64;

// The prototype covers the 2048-token target without hot-path allocation.
constexpr size_t kCachedPrefillMaxKeys = 2048;

void AccumulateCachedPrefillPair(const float* q0, const float* q1, float* out0, float* out1,
                                 size_t /* dims */, float scale, const std::byte* keys,
                                 const std::byte* values, size_t stride, size_t end0) noexcept {
    constexpr size_t dims = kCachedHeadDim;
    const size_t end1 = end0 + 1;
    if (end1 > kCachedPrefillMaxKeys) {
        AccumulateHeadPair<KVElementFormat::kF32, true>(q0, q1, out0, out1, dims, scale,
                                                        keys, values, stride, end0);
        return;
    }

    alignas(32) float scores[2][kCachedPrefillMaxKeys];
    HeadPair maximum{kNegativeInfinity, kNegativeInfinity};
    bool exceptional = false;
    for (size_t token = 0; token < end0; ++token) {
        const auto dot = DotPair<KVElementFormat::kF32>(q0, q1, keys + token * stride, dims);
        const float first = dot.first * scale;
        const float second = dot.second * scale;
        scores[0][token] = first;
        scores[1][token] = second;
        exceptional |= !__builtin_isfinite(first) || !__builtin_isfinite(second);
        if (maximum.first < first) {
            maximum.first = first;
        }
        if (maximum.second < second) {
            maximum.second = second;
        }
    }
    const float tail = Dot<KVElementFormat::kF32>(q1, keys + end0 * stride, dims) * scale;
    scores[1][end0] = tail;
    exceptional |= !__builtin_isfinite(tail);
    if (maximum.second < tail) {
        maximum.second = tail;
    }
    if (exceptional) {
        // Recompute both rows with the original NaN/Inf comparison semantics.
        AccumulateHeadPair<KVElementFormat::kF32, true>(q0, q1, out0, out1, dims, scale,
                                                        keys, values, stride, end0);
        return;
    }

    ClearHead(out0, dims);
    ClearHead(out1, dims);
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
            const __m256 v = LoadEight<KVElementFormat::kF32>(value + d * sizeof(float));
            _mm256_storeu_ps(out0 + d, _mm256_add_ps(_mm256_loadu_ps(out0 + d), _mm256_mul_ps(weights0, v)));
            _mm256_storeu_ps(out1 + d, _mm256_add_ps(_mm256_loadu_ps(out1 + d), _mm256_mul_ps(weights1, v)));
        }
    }
    const float tail_weight = ::expf(tail - maximum.second);
    denominator.second += tail_weight;
    const __m256 weights = _mm256_set1_ps(tail_weight);
    const auto* tail_value = values + end0 * stride;
    for (size_t d = 0; d < dims; d += 8) {
        const __m256 v = LoadEight<KVElementFormat::kF32>(tail_value + d * sizeof(float));
        _mm256_storeu_ps(out1 + d, _mm256_add_ps(_mm256_loadu_ps(out1 + d), _mm256_mul_ps(weights, v)));
    }
    const __m256 norm0 = _mm256_set1_ps(denominator.first);
    const __m256 norm1 = _mm256_set1_ps(denominator.second);
    for (size_t d = 0; d < dims; d += 8) {
        _mm256_storeu_ps(out0 + d, _mm256_div_ps(_mm256_loadu_ps(out0 + d), norm0));
        _mm256_storeu_ps(out1 + d, _mm256_div_ps(_mm256_loadu_ps(out1 + d), norm1));
    }
}

// NOLINTEND(portability-simd-intrinsics)

} // namespace

bool UseFlashDecode(const AttentionA32KernelArgs& args,
                    const KVCacheReadBinding& read) noexcept {
    return HasVectorWidth(args) && UseGroupedDecode(args, read) &&
           static_cast<size_t>(args.head_dim) <= kDecodeScratchFloatsPerSplit / 4;
}

Status RunFlashAttentionF32Avx2(const AttentionA32KernelArgs& args,
                                const KVCacheReadBinding& read) noexcept {
    AM_DCHECK(args.seq_len >= 2 && HasVectorWidth(args));
    return RunFlashPrefill(args, read);
}

Status RunAttentionF32CachedPrefillAvx2(const AttentionA32KernelArgs& args,
                                        const KVCacheReadBinding& read) noexcept {
    AM_DCHECK(args.head_dim == kCachedHeadDim && args.seq_len >= 2 && HasVectorWidth(args));
    return RunPairedPrefill<KVElementFormat::kF32, false, AccumulateCachedPrefillPair>(args, read);
}

template<size_t MaxSplits>
Status RunFlashDecode(const AttentionA32KernelArgs& args, const KVCacheReadBinding& read) noexcept {
    if (!UseFlashDecode(args, read)) {
        return RunAttentionF32TwoPassAvx2(args, read);
    }

    const size_t group_size = static_cast<size_t>(args.num_q_heads / args.num_kv_heads);
    const size_t head_dim = static_cast<size_t>(args.head_dim);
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
