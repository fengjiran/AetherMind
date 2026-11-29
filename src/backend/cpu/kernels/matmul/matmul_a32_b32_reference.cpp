#include "matmul_gemm_internal.h"

namespace aethermind::cpu::detail {

Status RunMatMulF32Reference(const MatMulArgs& args) noexcept {
    return RunMatMulF32Batches<RunGemmA32W32Reference>(args);
}

} // namespace aethermind::cpu::detail
