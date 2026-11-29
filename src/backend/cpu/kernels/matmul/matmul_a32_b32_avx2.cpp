#include "matmul_gemm_internal.h"

namespace aethermind::cpu::detail {

Status RunMatMulA32B32Avx2Fma(const MatMulArgs& args) noexcept {
    return RunMatMulF32Batches<RunGemmA32W32Avx2Fma>(args);
}

} // namespace aethermind::cpu::detail
