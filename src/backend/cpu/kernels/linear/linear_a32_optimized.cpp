#include "linear_internal.h"

namespace aethermind::cpu::detail {

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
Status RunLinearF32Bf16Avx2Fma(const LinearArgs& args) noexcept {
    if (!TryRunGemmA32Bf16Avx2Fma(MakeLinearGemmArgs(args))) {
        return RunLinearF32Bf16Ref(args);
    }
    return Status::Ok();
}
#endif

#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
Status RunLinearF32F16Avx2Fma(const LinearArgs& args) noexcept {
    if (!TryRunGemmA32F16Avx2Fma(MakeLinearGemmArgs(args))) {
        return RunLinearF32F16Ref(args);
    }
    return Status::Ok();
}
#endif

} // namespace aethermind::cpu::detail
