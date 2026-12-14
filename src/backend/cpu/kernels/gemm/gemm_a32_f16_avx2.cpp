#include "gemm_internal.h"

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include "gemm_a32_b16_avx2_internal.h"
#endif

namespace aethermind::cpu::detail {

bool TryRunGemmA32F16Avx2Fma(const GemmArgs& args) noexcept {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    return TryGemmA32B16Avx2Fma<F16GemmBOperandOps>(args);
#else
    return false;
#endif
}

} // namespace aethermind::cpu::detail
