#include "backend/cpu/kernels/gemm/gemm_a32_w32_policy.h"
#include "matmul_gemm_internal.h"

namespace aethermind::cpu::detail {
namespace {

using MatMulGemmEntry = void (*)(const GemmArgs&) noexcept;

// Every batch shares one extent and stride set, so the RHS layout is selected
// once before the batch loop instead of per batch.
MatMulGemmEntry SelectF32Avx2Entry(const MatMulArgs& args) noexcept {
    const GemmArgs probe{
            .m = args.m,
            .n = args.n,
            .k = args.k,
            .lhs_m_stride = args.lhs_m_stride,
            .lhs_k_stride = args.lhs_k_stride,
            .rhs_k_stride = args.rhs_k_stride,
            .rhs_n_stride = args.rhs_n_stride,
            .output_m_stride = args.output_m_stride,
            .output_n_stride = args.output_n_stride,
    };
    switch (SelectF32Avx2RhsContiguity(probe)) {
        case F32RhsContiguity::kKContiguous:
            return &RunGemmA32W32KContiguousAvx2;
        case F32RhsContiguity::kNContiguous:
            return &RunGemmA32W32NContiguousAvx2;
        case F32RhsContiguity::kUnsupported:
            break;
    }
    return &RunGemmA32W32Scalar;
}

} // namespace

Status RunMatMulA32B32Avx2Fma(const MatMulArgs& args) noexcept {
    return RunMatMulBatches<sizeof(float)>(args, SelectF32Avx2Entry(args));
}

} // namespace aethermind::cpu::detail
