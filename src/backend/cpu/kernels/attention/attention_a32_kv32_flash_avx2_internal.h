#ifndef AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_A32_KV32_FLASH_AVX2_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_ATTENTION_ATTENTION_A32_KV32_FLASH_AVX2_INTERNAL_H

/// @file attention_a32_kv32_flash_avx2_internal.h
/// @brief Direct FP32 AVX2 Attention experiment entry points.

#include "attention_internal.h"

namespace aethermind::cpu::detail {

// Direct FP32 AVX2 experimental entries.
// Callers must validate the bindings and AVX2/FMA support.
Status RunAttentionF32CachedPrefillAvx2(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;

/// @brief Runs the FP32 online Prefill candidate with rescaling for direct comparisons.
///
/// The Flash path requires head_dim=64, at least two query rows, and unit
/// Q/output column strides. Other shapes or strides use two-pass Attention.
/// The online update permits rescaling and can replay individual rows with
/// two-pass Attention.
Status RunOnlinePrefillAvx2(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;

Status RunAttentionF32OnlineDecodeAvx2(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;
Status RunAttentionF32SplitDecodeAvx2(const AttentionA32KernelArgs&, const KVCacheReadBinding&) noexcept;

} // namespace aethermind::cpu::detail

#endif
