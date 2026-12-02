#include "attention_a32_kv32_cached_prefill_avx2_internal.h"
#include "attention_a32_kv32_flash_avx2_internal.h"
#include "attention_avx2_internal.h"

namespace aethermind::cpu::detail {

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
    return RunContiguousHeads<KVElementFormat::kF32>(args, read);
}

Status RunAttentionF32OnlinePrefillAvx2(const AttentionA32KernelArgs& args,
                                        const KVCacheReadBinding& read) noexcept {
    if (args.head_dim != 64 || args.seq_len < 2 || !HasVectorWidth(args)) {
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

Status RunAttentionF32Avx2(const AttentionA32KernelArgs& args,
                           const KVCacheReadBinding& read) noexcept {
#if defined(AETHERMIND_EXPERIMENTAL_ONLINE_DECODE)
    if (UseFlashDecode(args, read)) {
        return RunAttentionF32OnlineDecodeAvx2(args, read);
    }
#elif defined(AETHERMIND_EXPERIMENTAL_SPLIT_DECODE)
    if (UseFlashDecode(args, read)) {
        return RunAttentionF32SplitDecodeAvx2(args, read);
    }
#endif
#if defined(AETHERMIND_EXPERIMENTAL_CACHED_PREFILL)
    if (args.seq_len >= kMinPairedPrefillRows && args.head_dim == kCachedHeadDim && HasVectorWidth(args)) {
        return RunPairedPrefill<KVElementFormat::kF32, false, AccumulateCachedPrefillPair>(args, read);
    }
#endif
#if defined(AETHERMIND_EXPERIMENTAL_ONLINE_PREFILL)
    if (args.seq_len >= kMinPairedPrefillRows && args.head_dim == kOnlineHeadDim && HasVectorWidth(args)) {
        return RunPairedPrefill<KVElementFormat::kF32, false, AccumulateOnlinePrefillPair<true>>(args, read);
    }
#endif
    return RunAttentionF32TwoPassAvx2(args, read);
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
