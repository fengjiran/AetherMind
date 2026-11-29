#include "linear_gemm_internal.h"

namespace aethermind::cpu::detail {

Status RunLinearF32Avx2Fma(const LinearA32W32KernelArgs& args) noexcept {
    return RunGemmA32W32Avx2Fma(MakeLinearGemmArgs(args));
}

} // namespace aethermind::cpu::detail
