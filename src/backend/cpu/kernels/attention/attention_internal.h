#ifndef AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_INTERNAL_H

/// @file attention_internal.h
/// @brief Prepared arguments and compute entry points for CPU Attention.

#include "aethermind/base/kv_cache_binding.h"
#include "aethermind/base/status.h"
#include "aethermind/dtypes/data_type.h"

#include <cstddef>
#include <cstdint>

namespace aethermind::cpu::detail {

/// @brief Immutable attention geometry frozen from AttentionParams.
///
/// Phase 1 uses the standard scaled dot-product factor `1 / sqrt(head_dim)`.
/// Model-specific scaling remains outside the current Attention semantic
/// parameters and therefore cannot vary per invocation.
struct AttentionKernelMetadata {
    int64_t num_q_heads{};
    int64_t num_kv_heads{};
    int64_t head_dim{};
    float scale{};
};

/// @brief Cold-path-bound query/output views for one Attention step.
///
/// KV storage, visibility frontiers, and query positions are invocation-local
/// state supplied through KernelContext::kv_read, never prepared bindings.
struct AttentionA32KernelArgs {
    const float* query{};
    float* output{};
    int64_t seq_len{};
    int64_t num_q_heads{};
    int64_t num_kv_heads{};
    int64_t head_dim{};
    int64_t query_row_stride{};
    int64_t query_col_stride{};
    int64_t output_row_stride{};
    int64_t output_col_stride{};
    float scale{};
};

/// @brief Runs prevalidated causal scaled dot-product FP32 Attention.
Status RunAttentionF32Reference(const AttentionA32KernelArgs& args,
                                const KVCacheReadBinding& read) noexcept;

/// @brief Runs prevalidated causal scaled dot-product Attention over a KV16 cache.
///
/// Q/output stay F32; K/V are widened from the F16/BF16 cache on read. The
/// reduction is fixed F32 (independent product/add, ascending head_dim and
/// visible token order); this TU is compiled with FMA contraction disabled.
/// `kv_dtype` must be scalar Float(16) or BFloat(16) and match the read
/// binding's storage dtype (validated by the caller).
Status RunAttentionKV16Reference(const AttentionA32KernelArgs& args,
                                 const KVCacheReadBinding& read,
                                 DataType kv_dtype) noexcept;

/// @brief Cold-path-bound A16 query/output views for one Attention step.
///
/// Q, K/V cache, and output share one 16-bit dtype. Score, softmax, and value
/// accumulation stay in F32 and the output is narrowed exactly once (frozen P4
/// placement).
struct AttentionA16KernelArgs {
    const std::byte* query{};
    std::byte* output{};
    DataType act_dtype{};
    int64_t seq_len{};
    int64_t num_q_heads{};
    int64_t num_kv_heads{};
    int64_t head_dim{};
    int64_t query_row_stride{};
    int64_t query_col_stride{};
    int64_t output_row_stride{};
    int64_t output_col_stride{};
    float scale{};
};

/// @brief Runs prevalidated causal scaled dot-product A16 Attention.
///
/// `act_dtype` must be scalar Float(16) or BFloat(16) and match the read
/// binding's storage dtype (validated by the caller). The reduction is fixed
/// F32 (independent product/add, ascending head_dim and visible token order);
/// this TU is compiled with FMA contraction disabled. Output head elements are
/// accumulated over a fixed-size stack block so the 16-bit output is narrowed
/// exactly once without per-invocation allocation.
Status RunAttentionA16Reference(const AttentionA16KernelArgs& args,
                                const KVCacheReadBinding& read) noexcept;

// Optional kernels accept the same prevalidated arguments as their references.
Status RunAttentionF32Avx2(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;
Status RunAttentionF32TwoPassAvx2(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;
// Direct experimental compute entry. Requires validated FP32 bindings and AVX2/FMA.
Status RunAttentionF32CachedPrefillAvx2(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;
Status RunAttentionF32OnlinePrefillAvx2(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;
Status RunAttentionF32OnlineDecodeAvx2(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;
Status RunAttentionF32SplitDecodeAvx2(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;
Status RunAttentionKVF16Avx2(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;
Status RunAttentionKVBF16Avx2(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;
Status RunAttentionBF16Avx2(const AttentionA16KernelArgs&, const KVCacheReadBinding&) noexcept;

} // namespace aethermind::cpu::detail

#endif // AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_INTERNAL_H
