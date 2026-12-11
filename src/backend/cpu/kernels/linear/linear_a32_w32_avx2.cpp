#include "linear_gemm_internal.h"

namespace aethermind::cpu::detail {

Status RunLinearF32Avx2Fma(const LinearA32W32KernelArgs& args) noexcept {
    RunGemmA32W32Avx2(MakeLinearGemmArgs(args));
    return Status::Ok();
}

Status RunLinearF32Avx2KContiguous(const LinearA32W32KernelArgs& args) noexcept {
    RunGemmA32W32KContiguousAvx2(MakeLinearGemmArgs(args));
    return Status::Ok();
}

Status RunLinearF32Avx2NContiguous(const LinearA32W32KernelArgs& args) noexcept {
    RunGemmA32W32NContiguousAvx2(MakeLinearGemmArgs(args));
    return Status::Ok();
}

} // namespace aethermind::cpu::detail
