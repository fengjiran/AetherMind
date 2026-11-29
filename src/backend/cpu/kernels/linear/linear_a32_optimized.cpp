#include "linear_gemm_internal.h"

namespace aethermind::cpu::detail {

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
Status RunLinearF32Bf16Avx2Fma(const LinearA32W16KernelArgs& args) noexcept {
    if (!TryRunGemmA32WBf16Avx2Fma(MakeLinearGemmArgs(args))) {
        return RunLinearF32W16Reference(args);
    }
    return Status::Ok();
}
#endif

#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
Status RunLinearF32F16Avx2Fma(const LinearA32W16KernelArgs& args) noexcept {
    if (!TryRunGemmA32WF16Avx2Fma(MakeLinearGemmArgs(args))) {
        return RunLinearF32W16Reference(args);
    }
    return Status::Ok();
}
#endif

} // namespace aethermind::cpu::detail
