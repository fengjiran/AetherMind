#include "matmul_gemm_internal.h"

namespace aethermind::cpu::detail {

Status RunMatMulF32Reference(const MatMulArgs& args) noexcept {
    return RunBatchMatMulF32<RunGemmA32B32Reference>(args);
}

} // namespace aethermind::cpu::detail
