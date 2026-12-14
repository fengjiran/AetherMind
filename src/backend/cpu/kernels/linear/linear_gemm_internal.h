#ifndef AETHERMIND_BACKEND_CPU_KERNELS_LINEAR_LINEAR_GEMM_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_LINEAR_LINEAR_GEMM_INTERNAL_H

#include "aethermind/base/check.h"
#include "backend/cpu/kernels/gemm/gemm_internal.h"
#include "linear_internal.h"

namespace aethermind::cpu::detail {

/// @brief Whether `args`' six Linear strides fit one GEMM contract.
///
/// Params builders must reject the inexpressible combinations; the execution
/// time conversion in MakeLinearGemmArgs is then a pure restatement.
template<class Args>
constexpr bool IsGemmContractExpressible(const Args& args) noexcept {
    return IsSupportedGemmStridePair(args.input_row_stride, args.input_col_stride) &&
           IsSupportedGemmStridePair(args.weight_row_stride, args.weight_col_stride) &&
           IsSupportedGemmStridePair(args.output_row_stride, args.output_col_stride);
}

template<class Args>
GemmArgs MakeLinearGemmArgs(const Args& args) noexcept {
    AM_DCHECK(IsGemmContractExpressible(args));
    // Linear stores W as [N, K], while GEMM addresses its RHS as [K, N].
    return GemmArgs{
            .a = reinterpret_cast<const std::byte*>(args.input),
            .b = reinterpret_cast<const std::byte*>(args.weight),
            .c = reinterpret_cast<std::byte*>(args.output),
            .m = args.row_count,
            .n = args.out_features,
            .k = args.in_features,
            .a_m_stride = args.input_row_stride,
            .a_k_stride = args.input_col_stride,
            .b_k_stride = args.weight_col_stride,
            .b_n_stride = args.weight_row_stride,
            .c_m_stride = args.output_row_stride,
            .c_n_stride = args.output_col_stride,
    };
}

} // namespace aethermind::cpu::detail

#endif // AETHERMIND_BACKEND_CPU_KERNELS_LINEAR_LINEAR_GEMM_INTERNAL_H
