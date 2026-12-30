#include "backend/cpu/kernels/linear/linear_internal.h"
#include "gate_up_linear_internal.h"

namespace aethermind::cpu::detail {
namespace {

template<auto Runner, class Args, class Weight>
Status RunProjection(const Args& args, const Weight* weight, float* output,
                     int64_t n, int64_t output_row_stride, int64_t output_col_stride) noexcept {
    const LinearArgs projection{
            .input = reinterpret_cast<const std::byte*>(args.input),
            .weight = reinterpret_cast<const std::byte*>(weight),
            .output = reinterpret_cast<std::byte*>(output),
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
    return Runner(projection);
}

Status RunProjectionBound(const GateUpLinearA32W32KernelArgs& args, LinearA32W32Driver runner,
                          const float* weight, float* output, int64_t n,
                          int64_t output_row_stride, int64_t output_col_stride) noexcept {
    const LinearArgs projection{
            .input = reinterpret_cast<const std::byte*>(args.input),
            .weight = reinterpret_cast<const std::byte*>(weight),
            .output = reinterpret_cast<std::byte*>(output),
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

template<auto Runner, class Args>
Status RunProjections(const Args& args) noexcept {
    if (args.row_count == 0) {
        return Status::Ok();
    }
    AM_RETURN_IF_ERROR((RunProjection<Runner>(args, args.gate_weight, args.gate, args.gate_out_features, args.gate_row_stride, args.gate_col_stride)));
    return RunProjection<Runner>(args, args.up_weight, args.up, args.up_out_features, args.up_row_stride, args.up_col_stride);
}

} // namespace

Status RunGateUpLinearF32Scalar(const GateUpLinearA32W32KernelArgs& args) noexcept {
    return RunProjections<&RunLinearF32Scalar>(args);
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
    return RunProjections<&RunLinearF32Bf16Avx2Fma>(args);
}
#endif

#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
Status RunGateUpLinearF32F16Avx2Fma(const GateUpLinearA32W16KernelArgs& args) noexcept {
    return RunProjections<&RunLinearF32F16Avx2Fma>(args);
}
#endif

} // namespace aethermind::cpu::detail
