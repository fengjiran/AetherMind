#include "linear_gemm_internal.h"

namespace aethermind::cpu::detail {

Status RunLinearF32Avx2RhsKContig(const LinearA32W32KernelArgs& args) noexcept {
    RunGemmA32B32RhsKContigAvx2(MakeLinearGemmArgs(args));
    return Status::Ok();
}

Status RunLinearF32Avx2RhsNContig(const LinearA32W32KernelArgs& args) noexcept {
    RunGemmA32B32RhsNContigAvx2(MakeLinearGemmArgs(args));
    return Status::Ok();
}

} // namespace aethermind::cpu::detail
