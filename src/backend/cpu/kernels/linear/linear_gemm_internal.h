#ifndef AETHERMIND_BACKEND_CPU_KERNELS_LINEAR_LINEAR_GEMM_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_LINEAR_LINEAR_GEMM_INTERNAL_H

#include "backend/cpu/kernels/gemm/gemm_internal.h"
#include "linear_internal.h"

namespace aethermind::cpu::detail {

template<class Args>
GemmArgs MakeLinearGemmArgs(const Args& args) noexcept {
    // Linear stores W as [N, K], while GEMM addresses its RHS as [K, N].
    return GemmArgs{
            .lhs = reinterpret_cast<const std::byte*>(args.input),
            .rhs = reinterpret_cast<const std::byte*>(args.weight),
            .output = reinterpret_cast<std::byte*>(args.output),
            .m = args.row_count,
            .n = args.out_features,
            .k = args.in_features,
            .lhs_m_stride = args.input_row_stride,
            .lhs_k_stride = args.input_col_stride,
            .rhs_k_stride = args.weight_col_stride,
            .rhs_n_stride = args.weight_row_stride,
            .output_m_stride = args.output_row_stride,
            .output_n_stride = args.output_col_stride,
    };
}

} // namespace aethermind::cpu::detail

#endif // AETHERMIND_BACKEND_CPU_KERNELS_LINEAR_LINEAR_GEMM_INTERNAL_H
