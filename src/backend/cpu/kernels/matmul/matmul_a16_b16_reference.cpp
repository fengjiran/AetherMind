#include "matmul_gemm_internal.h"

namespace aethermind::cpu::detail {

Status RunMatMulA16B16Reference(const MatMulArgs& args, DataType dtype) noexcept {
    return RunMatMulBatches<sizeof(uint16_t)>(args, [dtype](const GemmArgs& matrix) noexcept {
        return RunGemmA16W16Reference(GemmA16W16Args{
                .gemm = matrix,
                .operand_dtype = dtype,
                .output_dtype = dtype,
        });
    });
}

} // namespace aethermind::cpu::detail
