#include "attention_a32_kv32_flash_avx2_internal.h"
#include "attention_avx2_internal.h"

namespace aethermind::cpu::detail {

Status RunAttentionF32Avx2(const AttentionA32KernelArgs& args,
                           const KVCacheReadBinding& read) noexcept {
    constexpr int64_t kMinFlashPrefillRows = 32;
    if (args.seq_len >= kMinFlashPrefillRows && HasVectorWidth(args)) {
        return RunFlashAttentionF32Avx2(args, read);
    }

    if (UseFlashDecode(args, read)) {
        return RunFlashDecode<1>(args, read);
    }

    return RunAttentionTwoPassF32Avx2(args, read);
}

Status RunAttentionTwoPassF32Avx2(const AttentionA32KernelArgs& args,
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

} // namespace aethermind::cpu::detail
