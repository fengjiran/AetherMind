#include "linear_gemm_internal.h"

namespace aethermind::cpu::detail {

Status RunLinearF32Avx2Fma(const LinearA32W32KernelArgs& args) noexcept {
    RunGemmA32W32Avx2Fma(MakeLinearGemmArgs(args));
    return Status::Ok();
}

} // namespace aethermind::cpu::detail
