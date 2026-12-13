#include "backend/cpu/kernels/gemm/gemm_internal.h"
#include "gate_up_linear_internal.h"

namespace aethermind::cpu::detail {
namespace {

void RunProjection(const GateUpLinearA32W32KernelArgs& args,
                   const float* weight,
                   float* output,
                   int64_t out_features,
                   int64_t output_row_stride,
                   int64_t output_col_stride) noexcept {
    RunGemmA32W32Reference(MakeGemmArgsFromStrides(
            reinterpret_cast<const std::byte*>(args.in_features == 0 ? nullptr : args.input),
            reinterpret_cast<const std::byte*>(args.in_features == 0 ? nullptr : weight),
            reinterpret_cast<std::byte*>(output),
            args.row_count, out_features, args.in_features,
            args.input_row_stride, args.input_col_stride,
            1, args.in_features,
            output_row_stride, output_col_stride));
}

} // namespace

Status RunGateUpLinearF32Reference(const GateUpLinearA32W32KernelArgs& args) noexcept {
    if (args.row_count == 0) {
        return Status::Ok();
    }

    RunProjection(args, args.gate_weight, args.gate,
                  args.gate_out_features, args.gate_row_stride, args.gate_col_stride);
    RunProjection(args, args.up_weight, args.up,
                  args.up_out_features, args.up_row_stride, args.up_col_stride);
    return Status::Ok();
}

} // namespace aethermind::cpu::detail
