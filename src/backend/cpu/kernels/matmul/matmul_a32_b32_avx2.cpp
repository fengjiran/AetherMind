#include "backend/cpu/kernels/gemm/gemm_a32_b32_policy.h"
#include "matmul_internal.h"

namespace aethermind::cpu::detail {

Status RunMatMulA32B32Avx2(const MatMulArgs& args) noexcept {
    GemmArgs probe{
            .a = nullptr,
            .b = nullptr,
            .c = nullptr,
            .m = args.m,
            .n = args.n,
            .k = args.k,
            .a_m_stride = args.lhs_m_stride,
            .a_k_stride = args.lhs_k_stride,
            .b_k_stride = args.rhs_k_stride,
            .b_n_stride = args.rhs_n_stride,
            .c_m_stride = args.output_m_stride,
            .c_n_stride = args.output_n_stride,
    };

    // Every batch shares one extent and stride set, so the RHS layout is
    // selected once before the batch loop instead of per batch.
    auto entry = &RunGemmA32B32Scalar;
    switch (SelectF32RhsContiguityAvx2(probe)) {
        case F32RhsContiguity::kKContig:
            entry = &RunGemmA32B32RhsKContigAvx2;
            break;
        case F32RhsContiguity::kNContig:
            entry = &RunGemmA32B32RhsNContigAvx2;
            break;
        case F32RhsContiguity::kUnsupported:
            break;
    }
    return RunBatchMatMul<sizeof(float)>(args, entry);
}

} // namespace aethermind::cpu::detail
