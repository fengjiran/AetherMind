#include "attention_avx2_internal.h"

namespace aethermind::cpu::detail {

Status RunAttentionBF16Avx2(const AttentionA16KernelArgs& args,
                            const KVCacheReadBinding& read) noexcept {
    if (!HasVectorWidth(args) || static_cast<size_t>(args.head_dim) > kMaxA16HeadDim) {
        return RunAttentionA16Reference(args, read);
    }

    if (UseGroupedDecode(args, read)) {
        return RunGroupedDecode<KVElementFormat::kBF16, true>(args, read);
    }

    if (args.seq_len >= kMinPairedPrefillRows) {
        return RunPairedPrefill<KVElementFormat::kBF16, true>(args, read);
    }
    return RunContiguousHeads<KVElementFormat::kBF16, true>(args, read);
}

} // namespace aethermind::cpu::detail
