#include "backend/cpu/kernels/linear/linear_internal.h"
#include "gate_up_linear_internal.h"
#include <type_traits>

namespace aethermind::cpu::detail {
namespace {

template<bool Reduced, auto Runner, class Args, class Weight>
Status RunProjection(const Args& args, const Weight* weight, float* output,
                     int64_t n, int64_t output_row_stride, int64_t output_col_stride) noexcept {
    using LinearArgs = std::conditional_t<Reduced, LinearA32W16KernelArgs, LinearA32W32KernelArgs>;
    LinearArgs projection{
            .input = args.input,
            .weight = weight,
            .output = output,
            .row_count = args.row_count,
            .in_features = args.in_features,
            .out_features = n,
            .input_row_stride = args.input_row_stride,
            .input_col_stride = args.input_col_stride,
            .weight_row_stride = args.in_features,
            .weight_col_stride = 1,
            .output_row_stride = output_row_stride,
            .output_col_stride = output_col_stride,
    };
    if constexpr (Reduced) {
        projection.weight_dtype = args.weight_dtype;
    }
    return Runner(projection);
}

Status RunProjectionBound(const GateUpLinearA32W32KernelArgs& args, LinearA32W32Driver runner,
                          const float* weight, float* output, int64_t n,
                          int64_t output_row_stride, int64_t output_col_stride) noexcept {
    const LinearA32W32KernelArgs projection{
            .input = args.input,
            .weight = weight,
            .output = output,
            .row_count = args.row_count,
            .in_features = args.in_features,
            .out_features = n,
            .input_row_stride = args.input_row_stride,
            .input_col_stride = args.input_col_stride,
            .weight_row_stride = args.in_features,
            .weight_col_stride = 1,
            .output_row_stride = output_row_stride,
            .output_col_stride = output_col_stride,
    };
    AM_DCHECK(runner != nullptr);
    return runner(projection);
}

template<bool Reduced, auto Runner, class Args>
Status RunProjections(const Args& args) noexcept {
    if (args.row_count == 0) {
        return Status::Ok();
    }
    AM_RETURN_IF_ERROR((RunProjection<Reduced, Runner>(args, args.gate_weight, args.gate, args.gate_out_features, args.gate_row_stride, args.gate_col_stride)));
    return RunProjection<Reduced, Runner>(args, args.up_weight, args.up, args.up_out_features, args.up_row_stride, args.up_col_stride);
}

} // namespace

Status RunGateUpLinearF32Scalar(const GateUpLinearA32W32KernelArgs& args) noexcept {
    return RunProjections<false, &RunLinearF32Scalar>(args);
}

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
Status RunGateUpLinearF32Bound(const GateUpLinearA32W32BoundArgs& args) noexcept {
    if (args.linear.row_count == 0) {
        return Status::Ok();
    }
    AM_RETURN_IF_ERROR((RunProjectionBound(args.linear, args.drivers[0],
                                           args.linear.gate_weight, args.linear.gate,
                                           args.linear.gate_out_features,
                                           args.linear.gate_row_stride,
                                           args.linear.gate_col_stride)));
    return RunProjectionBound(args.linear, args.drivers[1], args.linear.up_weight,
                              args.linear.up, args.linear.up_out_features,
                              args.linear.up_row_stride, args.linear.up_col_stride);
}
#endif

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
Status RunGateUpLinearF32Bf16Avx2Fma(const GateUpLinearA32W16KernelArgs& args) noexcept {
    return RunProjections<true, &RunLinearF32Bf16Avx2Fma>(args);
}
#endif

#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
Status RunGateUpLinearF32F16Avx2Fma(const GateUpLinearA32W16KernelArgs& args) noexcept {
    return RunProjections<true, &RunLinearF32F16Avx2Fma>(args);
}
#endif

} // namespace aethermind::cpu::detail
