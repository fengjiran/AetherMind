#ifndef AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_AVX2_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_AVX2_INTERNAL_H

/// @file attention_avx2_internal.h
/// @brief AVX2 Attention building blocks: dtype load/widen primitives,
///        single- and two-head accumulation, the per-head driver, and the
///        paired Prefill / grouped Decode phase drivers.
///
/// All helpers are local to the ISA translation unit (anonymous namespace) so
/// that weak-symbol coalescing cannot cross ISA boundaries.

#include "aethermind/backend/cpu/kernels/common/a16_utils.h"
#include "attention_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>

namespace aethermind::cpu::detail {
namespace {

// NOLINTBEGIN(portability-simd-intrinsics)
// --- Loads and widening ---

constexpr float kNegativeInfinity = -std::numeric_limits<float>::infinity();

enum class KVElementFormat {
    kF32,
    kF16,
    kBF16
};

template<KVElementFormat Format>
constexpr size_t kElementBytes = Format == KVElementFormat::kF32
                                         ? sizeof(float)
                                         : sizeof(uint16_t);

template<KVElementFormat Format>
float LoadScalar(const std::byte* data) noexcept {
    if constexpr (Format == KVElementFormat::kF32) {
        float value;
        std::memcpy(&value, data, sizeof(value));
        return value;
    } else {
        uint16_t bits;
        std::memcpy(&bits, data, sizeof(bits));
        if constexpr (Format == KVElementFormat::kF16) {
            return Half(bits, Half::from_bits());
        } else {
            return BFloat16(bits, BFloat16::from_bits());
        }
    }
}

template<KVElementFormat Format>
__m256 LoadEight(const std::byte* data) noexcept {
    if constexpr (Format == KVElementFormat::kF32) {
        __m256 values;
        std::memcpy(&values, data, sizeof(values));
        return values;
    } else {
        __m128i bits;
        std::memcpy(&bits, data, sizeof(bits));
        constexpr int16_t exponent = Format == KVElementFormat::kF16 ? 0x7C00 : 0x7F80;
        constexpr int16_t fraction = Format == KVElementFormat::kF16 ? 0x03FF : 0x007F;
        constexpr int16_t quiet_bit = Format == KVElementFormat::kF16 ? 0x0200 : 0x0040;
        const __m128i special = _mm_cmpeq_epi16(
                _mm_and_si128(bits, _mm_set1_epi16(exponent)),
                _mm_set1_epi16(exponent));
        const __m128i zero_fraction = _mm_cmpeq_epi16(
                _mm_and_si128(bits, _mm_set1_epi16(fraction)),
                _mm_setzero_si128());
        // Match the scalar widening contract before performing FP arithmetic.
        bits = _mm_or_si128(bits,
                            _mm_and_si128(_mm_andnot_si128(zero_fraction, special),
                                          _mm_set1_epi16(quiet_bit)));
        if constexpr (Format == KVElementFormat::kF16) {
            return _mm256_cvtph_ps(bits);
        } else {
            return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
        }
    }
}

template<KVElementFormat Format>
void WidenQueryHead(const std::byte* query, float* widened, size_t dims) noexcept {
    size_t d = 0;
    for (; d + 8 <= dims; d += 8) {
        _mm256_storeu_ps(widened + d, LoadEight<Format>(query + d * kElementBytes<Format>));
    }

    for (; d < dims; ++d) {
        widened[d] = LoadScalar<Format>(query + d * kElementBytes<Format>);
    }
}

// --- Dot products ---

template<KVElementFormat Format>
float Dot(const float* query, const std::byte* key, size_t dims) noexcept {
    float sum = 0.0f;
    size_t d = 0;
    for (; d + 8 <= dims; d += 8) {
        const __m256 products = _mm256_mul_ps(
                _mm256_loadu_ps(query + d),
                LoadEight<Format>(key + d * kElementBytes<Format>));
        float lanes[8];
        _mm256_storeu_ps(lanes, products);
        // Keep the reference's ascending FP32 additions. A tree reduction can
        // change overflow/NaN classification as well as finite rounding.
        for (float product: lanes) {
            sum += product;
        }
    }

    for (; d < dims; ++d) {
        sum += query[d] * LoadScalar<Format>(key + d * kElementBytes<Format>);
    }
    return sum;
}

struct HeadPair {
    float first{};
    float second{};
};

template<KVElementFormat Format>
HeadPair DotPair(const float* q0, const float* q1, const std::byte* key, size_t head_dim) noexcept {
    HeadPair sum;
    size_t d = 0;
    for (; d + 8 <= head_dim; d += 8) {
        const __m256 k = LoadEight<Format>(key + d * kElementBytes<Format>);
        float products0[8];
        float products1[8];
        _mm256_storeu_ps(products0, _mm256_mul_ps(_mm256_loadu_ps(q0 + d), k));
        _mm256_storeu_ps(products1, _mm256_mul_ps(_mm256_loadu_ps(q1 + d), k));
        // Interleave two independent chains without changing either head's order.
        for (size_t lane = 0; lane < 8; ++lane) {
            sum.first += products0[lane];
            sum.second += products1[lane];
        }
    }

    for (; d < head_dim; ++d) {
        const float k = LoadScalar<Format>(key + d * kElementBytes<Format>);
        sum.first += q0[d] * k;
        sum.second += q1[d] * k;
    }
    return sum;
}

// --- Head output ---

void ClearHead(float* output, size_t dims) noexcept {
    // Avoid a weak floating-point std::fill_n specialization in Debug.
    std::memset(output, 0, dims * sizeof(float));
}

void NormalizeAttentionHead(float* output, size_t head_dim, float denominator) noexcept {
    const __m256 norm = _mm256_set1_ps(denominator);
    size_t d = 0;
    for (; d + 8 <= head_dim; d += 8) {
        _mm256_storeu_ps(output + d, _mm256_div_ps(_mm256_loadu_ps(output + d), norm));
    }

    for (; d < head_dim; ++d) {
        output[d] /= denominator;
    }
}

// --- Two-pass accumulation ---

template<KVElementFormat Format>
void AccumulateHead(const float* query, float* output, size_t head_dim, float scale,
                    const std::byte* keys, const std::byte* values, size_t token_stride,
                    size_t key_end) noexcept {
    float max_logit = kNegativeInfinity;
    for (size_t token = 0; token < key_end; ++token) {
        const float logit = Dot<Format>(query, keys + token * token_stride, head_dim) * scale;
        // Keep both the reference's NaN comparison order and this FP helper in the ISA TU.
        if (max_logit < logit) {
            max_logit = logit;
        }
    }

    ClearHead(output, head_dim);
    float denominator = 0.0f;
    for (size_t token = 0; token < key_end; ++token) {
        const auto* value = values + token * token_stride;
        const float logit = Dot<Format>(query, keys + token * token_stride, head_dim) * scale;
        // Call the C overload directly so a Debug build cannot export an AVX-compiled
        // weak std::exp(float) definition that coalesces into the baseline path.
        const float weight = ::expf(logit - max_logit);
        denominator += weight;
        const __m256 weights = _mm256_set1_ps(weight);
        size_t d = 0;
        for (; d + 8 <= head_dim; d += 8) {
            const __m256 products = _mm256_mul_ps(
                    weights,
                    LoadEight<Format>(value + d * kElementBytes<Format>));
            _mm256_storeu_ps(output + d, _mm256_add_ps(_mm256_loadu_ps(output + d), products));
        }

        for (; d < head_dim; ++d) {
            output[d] += weight * LoadScalar<Format>(value + d * kElementBytes<Format>);
        }
    }

    NormalizeAttentionHead(output, head_dim, denominator);
}

// ExtraKeyForSecondQuery is used only for consecutive Prefill rows. The
// caller supplies the first row's exclusive end and validates both rows.
template<KVElementFormat Format, bool ExtraKeyForSecondQuery = false>
void AccumulateHeadPair(const float* q0, const float* q1, float* out0, float* out1,
                        size_t head_dim, float scale,
                        const std::byte* keys, const std::byte* values,
                        size_t token_stride, size_t key_end) noexcept {
    HeadPair max_logits{kNegativeInfinity, kNegativeInfinity};
    for (size_t token = 0; token < key_end; ++token) {
        const auto dot = DotPair<Format>(q0, q1, keys + token * token_stride, head_dim);
        const float logit0 = dot.first * scale;
        const float logit1 = dot.second * scale;
        if (max_logits.first < logit0) {
            max_logits.first = logit0;
        }

        if (max_logits.second < logit1) {
            max_logits.second = logit1;
        }
    }

    float tail_logit = 0.0f;
    if constexpr (ExtraKeyForSecondQuery) {
        tail_logit = Dot<Format>(q1, keys + key_end * token_stride, head_dim) * scale;
        if (max_logits.second < tail_logit) {
            max_logits.second = tail_logit;
        }
    }

    ClearHead(out0, head_dim);
    ClearHead(out1, head_dim);
    HeadPair denominator;
    for (size_t token = 0; token < key_end; ++token) {
        const auto dot = DotPair<Format>(q0, q1, keys + token * token_stride, head_dim);
        const float weight0 = ::expf(dot.first * scale - max_logits.first);
        const float weight1 = ::expf(dot.second * scale - max_logits.second);
        denominator.first += weight0;
        denominator.second += weight1;
        const __m256 weights0 = _mm256_set1_ps(weight0);
        const __m256 weights1 = _mm256_set1_ps(weight1);
        const auto* value = values + token * token_stride;
        size_t d = 0;
        for (; d + 8 <= head_dim; d += 8) {
            const __m256 v = LoadEight<Format>(value + d * kElementBytes<Format>);
            _mm256_storeu_ps(out0 + d, _mm256_add_ps(_mm256_loadu_ps(out0 + d),
                                                     _mm256_mul_ps(weights0, v)));
            _mm256_storeu_ps(out1 + d, _mm256_add_ps(_mm256_loadu_ps(out1 + d),
                                                     _mm256_mul_ps(weights1, v)));
        }

        for (; d < head_dim; ++d) {
            const float v = LoadScalar<Format>(value + d * kElementBytes<Format>);
            out0[d] += weight0 * v;
            out1[d] += weight1 * v;
        }
    }

    if constexpr (ExtraKeyForSecondQuery) {
        // A masked value must not be read or multiplied by zero: it may be NaN.
        const float weight = ::expf(tail_logit - max_logits.second);
        denominator.second += weight;
        const __m256 weights = _mm256_set1_ps(weight);
        const auto* value = values + key_end * token_stride;
        size_t d = 0;
        for (; d + 8 <= head_dim; d += 8) {
            const __m256 v = LoadEight<Format>(value + d * kElementBytes<Format>);
            _mm256_storeu_ps(out1 + d, _mm256_add_ps(_mm256_loadu_ps(out1 + d),
                                                     _mm256_mul_ps(weights, v)));
        }

        for (; d < head_dim; ++d) {
            out1[d] += weight * LoadScalar<Format>(value + d * kElementBytes<Format>);
        }
    }

    const __m256 norm0 = _mm256_set1_ps(denominator.first);
    const __m256 norm1 = _mm256_set1_ps(denominator.second);
    size_t d = 0;
    for (; d + 8 <= head_dim; d += 8) {
        _mm256_storeu_ps(out0 + d, _mm256_div_ps(_mm256_loadu_ps(out0 + d), norm0));
        _mm256_storeu_ps(out1 + d, _mm256_div_ps(_mm256_loadu_ps(out1 + d), norm1));
    }

    for (; d < head_dim; ++d) {
        out0[d] /= denominator.first;
        out1[d] /= denominator.second;
    }
}

// --- Per-head driver ---

bool HasVectorWidth(const auto& args) noexcept {
    return args.query_col_stride == 1 && args.output_col_stride == 1 && args.head_dim >= 8;
}

// A16 needs FP32 local storage for one widened Q and one accumulator. Larger
// heads retain the reference's fixed-size blocked implementation.
constexpr size_t kMaxA16HeadDim = 256;

template<KVElementFormat Format, bool A16 = false, typename Args>
Status RunPerHeadTwoPass(const Args& args, const KVCacheReadBinding& read,
                         size_t first_row = 0) noexcept {
    constexpr size_t act_bytes = A16 ? kElementBytes<Format> : sizeof(float);
    const auto head_dim = static_cast<size_t>(args.head_dim);
    const auto seq_len = static_cast<size_t>(args.seq_len);
    const auto num_q_heads = static_cast<size_t>(args.num_q_heads);
    const auto group_size = static_cast<size_t>(args.num_q_heads / args.num_kv_heads);
    const auto& storage = read.storage;
    for (size_t r = first_row; r < seq_len; ++r) {
        const size_t key_end = read.query_begin + r + 1;
        for (size_t head = 0; head < num_q_heads; ++head) {
            const size_t kv_offset = (head / group_size) * storage.head_stride_bytes;
            const auto* query = reinterpret_cast<const std::byte*>(args.query) +
                                (r * args.query_row_stride + head * head_dim) * act_bytes;
            auto* output = reinterpret_cast<std::byte*>(args.output) +
                           (r * args.output_row_stride + head * head_dim) * act_bytes;
            if constexpr (A16) {
                float widened[kMaxA16HeadDim];
                float accum[kMaxA16HeadDim];
                WidenQueryHead<Format>(query, widened, head_dim);
                AccumulateHead<Format>(widened, accum, head_dim, args.scale,
                                       storage.key_data + kv_offset,
                                       storage.value_data + kv_offset,
                                       storage.token_stride_bytes, key_end);
                for (size_t d = 0; d < head_dim; ++d) {
                    StoreA16Element(output + d * act_bytes, accum[d], args.act_dtype);
                }
            } else {
                AccumulateHead<Format>(reinterpret_cast<const float*>(query),
                                       reinterpret_cast<float*>(output),
                                       head_dim, args.scale,
                                       storage.key_data + kv_offset,
                                       storage.value_data + kv_offset,
                                       storage.token_stride_bytes, key_end);
            }
        }
    }
    return Status::Ok();
}

// --- Paired Prefill driver ---

// Short Prefill retains the per-head driver; the floor is covered by the
// local A/B matrix and is independent of the invocation's KV capacity.
constexpr int64_t kMinPairedPrefillRows = 32;

// FlashAttention Prefill routing floor. The tile kernel accepts any row
// count; 32 is carried over from the per-head baseline and stays under
// review until short-shape A/B moves it.
constexpr int64_t kMinFlashPrefillRows = 32;

template<KVElementFormat Format, bool A16 = false, typename Args>
Status RunPairedPrefill(const Args& args, const KVCacheReadBinding& read) noexcept {
    const auto seq_len = static_cast<size_t>(args.seq_len);
    const auto head_dim = static_cast<size_t>(args.head_dim);
    const auto group_size = static_cast<size_t>(args.num_q_heads / args.num_kv_heads);
    const auto kv_heads = static_cast<size_t>(args.num_kv_heads);
    const auto& storage = read.storage;

    size_t r = 0;
    for (; r + 2 <= seq_len; r += 2) {
        const size_t key_end = read.query_begin + r + 1;
        for (size_t kv_head = 0; kv_head < kv_heads; ++kv_head) {
            const size_t kv_offset = kv_head * storage.head_stride_bytes;
            for (size_t i = 0; i < group_size; ++i) {
                const size_t head_offset = (kv_head * group_size + i) * head_dim;
                const size_t query_offset = r * args.query_row_stride + head_offset;
                const size_t output_offset = r * args.output_row_stride + head_offset;
                if constexpr (A16) {
                    constexpr size_t act_bytes = kElementBytes<Format>;
                    float widened[2][kMaxA16HeadDim];
                    float accum[2][kMaxA16HeadDim];
                    const auto* q0 = args.query + query_offset * act_bytes;
                    const auto* q1 = q0 + args.query_row_stride * act_bytes;
                    WidenQueryHead<Format>(q0, widened[0], head_dim);
                    WidenQueryHead<Format>(q1, widened[1], head_dim);
                    AccumulateHeadPair<Format, true>(widened[0], widened[1],
                                                     accum[0], accum[1],
                                                     head_dim, args.scale,
                                                     storage.key_data + kv_offset,
                                                     storage.value_data + kv_offset,
                                                     storage.token_stride_bytes, key_end);
                    auto* out0 = args.output + output_offset * act_bytes;
                    auto* out1 = out0 + args.output_row_stride * act_bytes;
                    for (size_t d = 0; d < head_dim; ++d) {
                        StoreA16Element(out0 + d * act_bytes, accum[0][d], args.act_dtype);
                        StoreA16Element(out1 + d * act_bytes, accum[1][d], args.act_dtype);
                    }
                } else {
                    const auto* q0 = args.query + query_offset;
                    auto* out0 = args.output + output_offset;
                    AccumulateHeadPair<Format, true>(q0, q0 + args.query_row_stride,
                                                     out0, out0 + args.output_row_stride,
                                                     head_dim, args.scale,
                                                     storage.key_data + kv_offset,
                                                     storage.value_data + kv_offset,
                                                     storage.token_stride_bytes, key_end);
                }
            }
        }
    }

    if (r == seq_len) {
        return Status::Ok();
    }
    return RunPerHeadTwoPass<Format, A16>(args, read, r);
}

// --- Grouped Decode driver ---

constexpr size_t kMinGroupedDecodeContext = 16;

bool UseGroupedDecode(const auto& args, const KVCacheReadBinding& read) noexcept {
    // Shape and the invocation frontier identify an append of one token after
    // committed history; ordinary Prefill (including one token) stays per-head.
    return args.seq_len == 1 && read.query_end >= kMinGroupedDecodeContext &&
           read.query_begin == read.committed_end && args.num_q_heads > args.num_kv_heads;
}

template<KVElementFormat Format, bool A16 = false, typename Args>
Status RunGroupedDecode(const Args& args, const KVCacheReadBinding& read) noexcept {
    const auto dims = static_cast<size_t>(args.head_dim);
    const auto group_size = static_cast<size_t>(args.num_q_heads / args.num_kv_heads);
    const auto& storage = read.storage;
    for (size_t kv_head = 0; kv_head < static_cast<size_t>(args.num_kv_heads); ++kv_head) {
        const auto* keys = storage.key_data + kv_head * storage.head_stride_bytes;
        const auto* values = storage.value_data + kv_head * storage.head_stride_bytes;
        for (size_t i = 0; i < group_size; i += 2) {
            const size_t head_offset = (kv_head * group_size + i) * dims;
            const bool paired = group_size - i >= 2;
            if constexpr (A16) {
                // Reuse bounded scratch for at most two heads, independent of context.
                float widened[2][kMaxA16HeadDim];
                float accum[2][kMaxA16HeadDim];
                const auto* q = args.query + head_offset * kElementBytes<Format>;
                WidenQueryHead<Format>(q, widened[0], dims);
                if (paired) {
                    WidenQueryHead<Format>(q + dims * kElementBytes<Format>, widened[1], dims);
                    AccumulateHeadPair<Format>(widened[0], widened[1], accum[0], accum[1],
                                               dims, args.scale, keys, values, storage.token_stride_bytes, read.query_end);
                } else {
                    AccumulateHead<Format>(widened[0], accum[0], dims, args.scale,
                                           keys, values, storage.token_stride_bytes, read.query_end);
                }
                auto* out = args.output + head_offset * kElementBytes<Format>;
                for (size_t h = 0; h < (paired ? 2U : 1U); ++h) {
                    for (size_t d = 0; d < dims; ++d) {
                        StoreA16Element(out + (h * dims + d) * kElementBytes<Format>, accum[h][d], args.act_dtype);
                    }
                }
            } else {
                const float* q = args.query + head_offset;
                float* out = args.output + head_offset;
                if (paired) {
                    AccumulateHeadPair<Format>(q, q + dims, out, out + dims, dims, args.scale,
                                               keys, values, storage.token_stride_bytes, read.query_end);
                } else {
                    AccumulateHead<Format>(q, out, dims, args.scale,
                                           keys, values, storage.token_stride_bytes, read.query_end);
                }
            }
        }
    }
    return Status::Ok();
}

// NOLINTEND(portability-simd-intrinsics)
} // namespace
} // namespace aethermind::cpu::detail
#endif
