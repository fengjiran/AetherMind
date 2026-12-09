#include "linear_gemm_internal.h"

namespace aethermind::cpu::detail {

Status RunLinearF32Scalar(const LinearA32W32KernelArgs& args) noexcept {
    RunGemmA32W32Scalar(MakeLinearGemmArgs(args));
    return Status::Ok();
}

} // namespace aethermind::cpu::detail
