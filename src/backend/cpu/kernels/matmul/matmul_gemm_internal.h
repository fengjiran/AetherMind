#ifndef AETHERMIND_BACKEND_CPU_KERNELS_MATMUL_MATMUL_GEMM_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_MATMUL_MATMUL_GEMM_INTERNAL_H

#include "aethermind/base/check.h"
#include "backend/cpu/kernels/gemm/gemm_internal.h"
#include "matmul_internal.h"

#include <type_traits>

namespace aethermind::cpu::detail {

/// @brief Whether `args`' accessed operand stride pairs are supported.
///
/// Degenerate extents are exempt: an empty batch or an empty output is never
/// written, and a zero-`k` reduction reads neither input, so the stride pairs
/// of the untouched operands carry no information. The binding-time builder
/// rejects every other inexpressible combination; the per-batch conversion
/// below is then a pure restatement.
constexpr bool IsGemmContractExpressible(const MatMulArgs& args) noexcept {
    if (args.batch_count == 0 || args.m == 0 || args.n == 0) {
        return true;
    }
    if (!IsSupportedGemmStridePair(args.output_m_stride, args.output_n_stride)) {
        return false;
    }
    if (args.k == 0) {
        return true;
    }
    return IsSupportedGemmStridePair(args.lhs_m_stride, args.lhs_k_stride) &&
           IsSupportedGemmStridePair(args.rhs_k_stride, args.rhs_n_stride);
}

template<size_t ElementBytes, typename RunGemm>
Status RunMatMulBatches(const MatMulArgs& args, RunGemm run_gemm) noexcept {
    if (args.batch_count == 0 || args.m == 0 || args.n == 0) {
        return Status::Ok();
    }
    AM_DCHECK(IsGemmContractExpressible(args));

    for (int64_t batch = 0; batch < args.batch_count; ++batch) {
        int64_t remainder = batch;
        // Binding bounds the accessed byte offsets. At zero K, the unused
        // input strides need not fit a signed offset and neither input is read.
        std::uintptr_t lhs_offset = 0;
        std::uintptr_t rhs_offset = 0;
        std::uintptr_t output_offset = 0;
        for (int32_t axis = args.batch_rank - 1; axis >= 0; --axis) {
            const auto coordinate = static_cast<std::uintptr_t>(remainder % args.batch_dims[axis]);
            remainder /= args.batch_dims[axis];
            lhs_offset += coordinate * static_cast<std::uintptr_t>(args.lhs_batch_strides[axis]);
            rhs_offset += coordinate * static_cast<std::uintptr_t>(args.rhs_batch_strides[axis]);
            output_offset += coordinate * static_cast<std::uintptr_t>(args.output_batch_strides[axis]);
        }

        const GemmArgs matrix = GemmArgs{
                .a = args.k == 0 ? nullptr : args.lhs + lhs_offset * ElementBytes,
                .b = args.k == 0 ? nullptr : args.rhs + rhs_offset * ElementBytes,
                .c = args.output + output_offset * ElementBytes,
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
        if constexpr (std::is_void_v<std::invoke_result_t<RunGemm, const GemmArgs&>>) {
            run_gemm(matrix);
        } else {
            AM_RETURN_IF_ERROR(run_gemm(matrix));
        }
    }
    return Status::Ok();
}

template<void (*RunGemm)(const GemmArgs&) noexcept>
Status RunMatMulF32Batches(const MatMulArgs& args) noexcept {
    return RunMatMulBatches<sizeof(float)>(args, [](const GemmArgs& matrix) noexcept {
        RunGemm(matrix);
    });
}

} // namespace aethermind::cpu::detail

#endif // AETHERMIND_BACKEND_CPU_KERNELS_MATMUL_MATMUL_GEMM_INTERNAL_H
