#include "linear_gemm_internal.h"

namespace aethermind::cpu::detail {

Status RunLinearF32Avx2RhsKContiguous(const LinearA32W32KernelArgs& args) noexcept {
    RunGemmA32B32RhsKContiguousAvx2(MakeLinearGemmArgs(args));
    return Status::Ok();
}

Status RunLinearF32Avx2RhsNContiguous(const LinearA32W32KernelArgs& args) noexcept {
    RunGemmA32B32RhsNContiguousAvx2(MakeLinearGemmArgs(args));
    return Status::Ok();
}

} // namespace aethermind::cpu::detail
