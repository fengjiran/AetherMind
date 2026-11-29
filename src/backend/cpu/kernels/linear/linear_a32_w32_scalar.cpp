#include "linear_gemm_internal.h"

namespace aethermind::cpu::detail {

Status RunLinearF32Scalar(const LinearA32W32KernelArgs& args) noexcept {
    return RunGemmA32W32Scalar(MakeLinearGemmArgs(args));
}

} // namespace aethermind::cpu::detail
