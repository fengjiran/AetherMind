#include "backend/cpu/kernels/gemm/gemm_internal.h"
#include "qkv_linear_internal.h"

namespace aethermind::cpu::detail {
namespace {

void RunProjection(const QkvLinearA32W32KernelArgs& args,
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

Status RunQkvLinearF32Reference(const QkvLinearA32W32KernelArgs& args) noexcept {
    if (args.row_count == 0) {
        return Status::Ok();
    }

    RunProjection(args, args.q_weight, args.query,
                  args.q_out_features, args.query_row_stride, args.query_col_stride);
    RunProjection(args, args.k_weight, args.key,
                  args.k_out_features, args.key_row_stride, args.key_col_stride);
    RunProjection(args, args.v_weight, args.value,
                  args.v_out_features, args.value_row_stride, args.value_col_stride);
    return Status::Ok();
}

} // namespace aethermind::cpu::detail
