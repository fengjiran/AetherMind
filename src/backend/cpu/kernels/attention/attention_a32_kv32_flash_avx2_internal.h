#ifndef AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_A32_KV32_FLASH_AVX2_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_A32_KV32_FLASH_AVX2_INTERNAL_H

/// @file attention_a32_kv32_flash_avx2_internal.h
/// @brief FP32 AVX2 entry points for FlashAttention Prefill, cached-score
///        Prefill, and online/split Flash Decode.

#include "attention_internal.h"

#include <cstddef>

namespace aethermind::cpu::detail {

/// @brief Runs FP32 score-cached Prefill.
///
/// Callers must validate the bindings and AVX2/FMA support and provide
/// head_dim=64, at least two query rows, and unit Q/output column strides.
Status RunAttentionF32CachedPrefillAvx2(const AttentionA32KernelArgs&,
                                        const KVCacheReadBinding&) noexcept;

/// @brief Runs FP32 FlashAttention Prefill.
///
/// Callers must validate the bindings and AVX2/FMA support and provide
/// head_dim>=8, at least two query rows, and unit Q/output column strides.
/// The online update permits rescaling; non-finite scores and values
/// propagate through the online arithmetic without per-row replay.
Status RunFlashAttentionF32Avx2(const AttentionA32KernelArgs&,
                                const KVCacheReadBinding&) noexcept;

inline constexpr size_t kMaxDecodeSplits = 8;

/// @brief Runs FP32 Flash Decode, with a two-pass fallback for ineligible calls.
/// A split limit of one selects the online variant.
/// The bounded stack scratch supports head dimensions from 8 through 512.
template<size_t MaxSplits = kMaxDecodeSplits>
Status RunFlashDecode(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;

extern template Status RunFlashDecode<1>(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;
extern template Status RunFlashDecode<kMaxDecodeSplits>(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;

/// @brief Whether the invocation satisfies the Flash Decode shape and layout requirements.
bool UseFlashDecode(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;

} // namespace aethermind::cpu::detail

#endif
