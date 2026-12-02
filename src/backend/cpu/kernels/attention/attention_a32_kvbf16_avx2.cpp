#include "attention_avx2_internal.h"

namespace aethermind::cpu::detail {

Status RunAttentionKVBF16Avx2(const AttentionA32KernelArgs& args,
                              const KVCacheReadBinding& read) noexcept {
    if (!HasVectorWidth(args)) {
        return RunAttentionKV16Reference(args, read, DataType::BFloat(16));
    }

    if (UseGroupedDecode(args, read)) {
        return RunGroupedDecode<KVElementFormat::kBF16>(args, read);
    }

    if (args.seq_len >= kMinPairedPrefillRows) {
        return RunPairedPrefill<KVElementFormat::kBF16>(args, read);
    }
    return RunContiguousHeads<KVElementFormat::kBF16>(args, read);
}

} // namespace aethermind::cpu::detail
