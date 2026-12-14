#include "matmul_gemm_internal.h"

namespace aethermind::cpu::detail {

Status RunMatMulA32B32Scalar(const MatMulArgs& args) noexcept {
    return RunMatMulF32Batches<RunGemmA32B32Scalar>(args);
}

} // namespace aethermind::cpu::detail
