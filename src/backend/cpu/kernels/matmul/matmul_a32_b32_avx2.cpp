#include "backend/cpu/kernels/gemm/gemm_a32_b32_policy.h"
#include "matmul_gemm_internal.h"

namespace aethermind::cpu::detail {
namespace {

using MatMulGemmEntry = void (*)(const GemmArgs&) noexcept;

// Every batch shares one extent and stride set, so the RHS layout is selected
// once before the batch loop instead of per batch.
MatMulGemmEntry SelectF32Avx2Entry(const MatMulArgs& args) noexcept {
    const GemmArgs probe = GemmArgs{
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
    switch (SelectF32Avx2RhsContiguity(probe)) {
        case F32RhsContiguity::kKContiguous:
            return &RunGemmA32B32RhsKContiguousAvx2;
        case F32RhsContiguity::kNContiguous:
            return &RunGemmA32B32RhsNContiguousAvx2;
        case F32RhsContiguity::kUnsupported:
            break;
    }
    return &RunGemmA32B32Scalar;
}

} // namespace

Status RunMatMulA32B32Avx2Fma(const MatMulArgs& args) noexcept {
    return RunMatMulBatches<sizeof(float)>(args, SelectF32Avx2Entry(args));
}

} // namespace aethermind::cpu::detail
