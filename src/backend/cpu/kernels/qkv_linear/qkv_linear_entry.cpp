#include "aethermind/backend/cpu/cpu_packed_weight_layout.h"
#include "aethermind/backend/cpu/kernels/common/alias_utils.h"
#include "aethermind/backend/cpu/kernels/common/layout_utils.h"
#include "aethermind/backend/cpu/packed_weight_validation.h"
#include "aethermind/backend/kernel_context.h"
#include "aethermind/backend/kernel_static_registration.h"
#include "aethermind/backend/kernel_types.h"
#include "aethermind/base/check.h"
#include "aethermind/operators/op_params.h"
#include "qkv_linear_internal.h"
#include "utils/overflow_check.h"

#include <array>
#include <cstddef>
#include <cstring>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace aethermind::cpu::detail {
namespace {

StatusOr<int64_t> TotalOutFeatures(const QkvLinearF32KernelMetadata& metadata) noexcept {
    if (metadata.q_out_features < 0 || metadata.k_out_features < 0 ||
        metadata.v_out_features < 0) {
        return Status::InvalidArgument(
                "QkvLinearKernelEntry requires non-negative output features");
    }

    int64_t qk_features = 0;
    int64_t total_features = 0;
    if (CheckOverflowAdd(metadata.q_out_features, metadata.k_out_features,
                         &qk_features) ||
        CheckOverflowAdd(qk_features, metadata.v_out_features,
                         &total_features)) {
        return Status::Overflow(
                "QkvLinearKernelEntry output feature count overflows int64_t");
    }
    return total_features;
}

StatusOr<QkvLinearF32KernelMetadata> ReadMetadata(
        std::span<const std::byte> attrs) noexcept {
    if (attrs.size() != sizeof(QkvLinearF32KernelMetadata)) {
        return Status::InvalidArgument(
                "QkvLinearKernelEntry requires QKV metadata in attrs");
    }

    QkvLinearF32KernelMetadata metadata{};
    std::memcpy(&metadata, attrs.data(), sizeof(metadata));
    AM_RETURN_IF_ERROR(TotalOutFeatures(metadata).status());
    return metadata;
}

Status BuildQkvLinearF32IdentityArgs(const KernelParamsBuildContext& context,
                                     void* params_buffer) noexcept {
    if (context.inputs.size() != 1U || context.outputs.size() != 3U) {
        return Status::InvalidArgument(
                "QkvLinear requires one activation input and three outputs");
    }

    if (!context.packed_weight.has_value()) {
        return Status::InvalidArgument(
                "QkvLinear requires a packed weight artifact");
    }

    AM_ASSIGN_OR_RETURN(const QkvLinearF32KernelMetadata metadata,
                        ReadMetadata(context.attrs));
    AM_ASSIGN_OR_RETURN(const int64_t total_out_features,
                        TotalOutFeatures(metadata));
    const TensorView& input = context.inputs[0];
    const MutableTensorView& query = context.outputs[0];
    const MutableTensorView& key = context.outputs[1];
    const MutableTensorView& value = context.outputs[2];

    if (!input.is_valid() || !query.is_valid() || !key.is_valid() || !value.is_valid()) {
        return Status::InvalidArgument(
                "QkvLinearKernelEntry requires valid TensorViews");
    }

    if (input.dtype() != DataType::Float32() || query.dtype() != DataType::Float32() ||
        key.dtype() != DataType::Float32() || value.dtype() != DataType::Float32()) {
        return Status::InvalidArgument(
                "QkvLinearKernelEntry requires float32 input and outputs");
    }

    const int32_t rank = input.rank();
    if (rank < 1 || query.rank() != rank || key.rank() != rank || value.rank() != rank) {
        return Status::InvalidArgument(
                "QkvLinearKernelEntry requires input "
                "and outputs with matching rank >= 1");
    }

    for (int32_t dim = 0; dim < rank - 1; ++dim) {
        if (query.dim(dim) != input.dim(dim) || key.dim(dim) != input.dim(dim) ||
            value.dim(dim) != input.dim(dim)) {
            return Status::InvalidArgument(
                    "QkvLinearKernelEntry requires matching leading dimensions");
        }
    }

    const int64_t in_features = input.dim(rank - 1);
    if (query.dim(rank - 1) != metadata.q_out_features ||
        key.dim(rank - 1) != metadata.k_out_features ||
        value.dim(rank - 1) != metadata.v_out_features) {
        return Status::InvalidArgument(
                "QkvLinearKernelEntry outputs do not match QKV feature metadata");
    }

    AM_RETURN_IF_ERROR(ValidateIdentityPackedWeight(
            *context.packed_weight, std::array{total_out_features, in_features},
            "QkvLinearKernelEntry"));

    AM_ASSIGN_OR_RETURN(const int64_t row_count,
                        ComputeFlattenedRowCount(input, "QkvLinearKernelEntry"));
    if (row_count == 0) {
        ::new (params_buffer) QkvLinearA32W32KernelArgs{
                .row_count = 0,
                .in_features = in_features,
                .q_out_features = metadata.q_out_features,
                .k_out_features = metadata.k_out_features,
                .v_out_features = metadata.v_out_features,
        };
        return Status::Ok();
    }

    AM_RETURN_IF_ERROR(ValidateF32GemmAlignment(context.inputs, context.outputs, "QkvLinearKernelEntry"));
    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis query_analysis,
                        AnalyzeRowwiseView(query, "QkvLinearKernelEntry q output"));
    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis key_analysis,
                        AnalyzeRowwiseView(key, "QkvLinearKernelEntry k output"));
    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis value_analysis,
                        AnalyzeRowwiseView(value, "QkvLinearKernelEntry v output"));
    AM_RETURN_IF_ERROR(ValidateRowwiseOutputLayout(
            "QkvLinearKernelEntry q output", query_analysis));
    AM_RETURN_IF_ERROR(ValidateRowwiseOutputLayout(
            "QkvLinearKernelEntry k output", key_analysis));
    AM_RETURN_IF_ERROR(ValidateRowwiseOutputLayout(
            "QkvLinearKernelEntry v output", value_analysis));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinear", query_analysis.footprint(), "q output",
            key_analysis.footprint(), "k output"));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinear", query_analysis.footprint(), "q output",
            value_analysis.footprint(), "v output"));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinear", key_analysis.footprint(), "k output",
            value_analysis.footprint(), "v output"));

    QkvLinearA32W32KernelArgs args{
            .query = query.data<float>(),
            .key = key.data<float>(),
            .value = value.data<float>(),
            .row_count = row_count,
            .in_features = in_features,
            .q_out_features = metadata.q_out_features,
            .k_out_features = metadata.k_out_features,
            .v_out_features = metadata.v_out_features,
            .query_row_stride = query_analysis.row_stride(),
            .query_col_stride = query_analysis.column_stride(),
            .key_row_stride = key_analysis.row_stride(),
            .key_col_stride = key_analysis.column_stride(),
            .value_row_stride = value_analysis.row_stride(),
            .value_col_stride = value_analysis.column_stride(),
    };

    if (in_features == 0 || total_out_features == 0) {
        if (in_features == 0 && total_out_features != 0 &&
            ((metadata.q_out_features != 0 &&
              !IsSupportedGemmStridePair(query_analysis.row_stride(), query_analysis.column_stride())) ||
             (metadata.k_out_features != 0 &&
              !IsSupportedGemmStridePair(key_analysis.row_stride(), key_analysis.column_stride())) ||
             (metadata.v_out_features != 0 &&
              !IsSupportedGemmStridePair(value_analysis.row_stride(), value_analysis.column_stride())))) {
            return Status::InvalidArgument(
                    "QkvLinear requires one unit stride per accessed operand");
        }
        ::new (params_buffer) QkvLinearA32W32KernelArgs(args);
        return Status::Ok();
    }

    if (input.data() == nullptr ||
        (metadata.q_out_features != 0 && query.data() == nullptr) ||
        (metadata.k_out_features != 0 && key.data() == nullptr) ||
        (metadata.v_out_features != 0 && value.data() == nullptr) ||
        context.packed_weight->data == nullptr) {
        return Status::InvalidArgument(
                "QkvLinearKernelEntry requires non-null data for non-empty tensors");
    }

    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis input_analysis,
                        AnalyzeRowwiseView(input, "QkvLinearKernelEntry input"));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinear", query_analysis.footprint(), "q output",
            input_analysis.footprint(), "input"));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinear", key_analysis.footprint(), "k output",
            input_analysis.footprint(), "input"));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinear", value_analysis.footprint(), "v output",
            input_analysis.footprint(), "input"));

    if (!std::in_range<int64_t>(context.packed_weight->nbytes)) {
        return Status::Overflow(
                "QkvLinearKernelEntry packed storage size exceeds int64_t");
    }

    AM_ASSIGN_OR_RETURN(
            const ByteAddrRange packed_range,
            BuildContiguousByteRange(context.packed_weight->data,
                                     static_cast<int64_t>(context.packed_weight->nbytes),
                                     size_t{1}, "QkvLinearKernelEntry packed weight"));
    for (const auto& [footprint, role]: std::array{
                 std::pair{query_analysis.footprint(), "q output"},
                 std::pair{key_analysis.footprint(), "k output"},
                 std::pair{value_analysis.footprint(), "v output"}}) {
        AM_RETURN_IF_ERROR(ValidateRowwiseDisjointFromContiguous(
                "CPU QkvLinear", footprint, role, packed_range,
                "packed weight"));
    }
    if (!IsSupportedGemmStridePair(input_analysis.row_stride(), input_analysis.column_stride()) ||
        (metadata.q_out_features != 0 &&
         !IsSupportedGemmStridePair(query_analysis.row_stride(), query_analysis.column_stride())) ||
        (metadata.k_out_features != 0 &&
         !IsSupportedGemmStridePair(key_analysis.row_stride(), key_analysis.column_stride())) ||
        (metadata.v_out_features != 0 &&
         !IsSupportedGemmStridePair(value_analysis.row_stride(), value_analysis.column_stride()))) {
        return Status::InvalidArgument(
                "QkvLinear requires one unit stride per accessed operand");
    }

    int64_t key_weight_offset = 0;
    int64_t value_weight_row = 0;
    int64_t value_weight_offset = 0;
    if (CheckOverflowMul(metadata.q_out_features, in_features, &key_weight_offset) ||
        CheckOverflowAdd(metadata.q_out_features, metadata.k_out_features,
                         &value_weight_row) ||
        CheckOverflowMul(value_weight_row, in_features, &value_weight_offset)) {
        return Status::Overflow(
                "QkvLinearKernelEntry packed weight offsets overflow int64_t");
    }

    args.input = input.data<float>();
    const auto* packed_data = static_cast<const float*>(context.packed_weight->data);
    args.q_weight = packed_data;
    args.k_weight = packed_data + key_weight_offset;
    args.v_weight = packed_data + value_weight_offset;
    args.input_row_stride = input_analysis.row_stride();
    args.input_col_stride = input_analysis.column_stride();
    ::new (params_buffer) QkvLinearA32W32KernelArgs(args);
    return Status::Ok();
}

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
LinearA32W32Driver SelectProjectionDriver(const QkvLinearA32W32KernelArgs& args,
                                          const float* weight, float* output, int64_t n,
                                          int64_t output_row_stride,
                                          int64_t output_col_stride) noexcept {
    return SelectLinearF32Driver(LinearArgs{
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
                                 },
                                 true);
}

Status BuildQkvLinearF32BoundArgs(const KernelParamsBuildContext& context,
                                  void* params_buffer) noexcept {
    QkvLinearA32W32KernelArgs linear;
    AM_RETURN_IF_ERROR(BuildQkvLinearF32IdentityArgs(context, &linear));
    const QkvLinearA32W32BoundArgs bound{
            .linear = linear,
            .drivers = {
                    SelectProjectionDriver(linear, linear.q_weight, linear.query,
                                           linear.q_out_features, linear.query_row_stride,
                                           linear.query_col_stride),
                    SelectProjectionDriver(linear, linear.k_weight, linear.key,
                                           linear.k_out_features, linear.key_row_stride,
                                           linear.key_col_stride),
                    SelectProjectionDriver(linear, linear.v_weight, linear.value,
                                           linear.v_out_features, linear.value_row_stride,
                                           linear.value_col_stride),
            },
    };
    ::new (params_buffer) QkvLinearA32W32BoundArgs(bound);
    return Status::Ok();
}
#endif

template<bool Bfloat>
Status BuildQkvLinearF32W16ReferenceArgs(const KernelParamsBuildContext& context,
                                         void* params_buffer) noexcept {
    if (context.inputs.size() != 1U || context.outputs.size() != 3U) {
        return Status::InvalidArgument(
                "QkvLinearW16 requires one activation input and three outputs");
    }

    if (!context.packed_weight.has_value()) {
        return Status::InvalidArgument(
                "QkvLinearW16 requires a packed weight artifact");
    }

    AM_ASSIGN_OR_RETURN(const QkvLinearF32KernelMetadata metadata,
                        ReadMetadata(context.attrs));
    AM_ASSIGN_OR_RETURN(const int64_t total_out_features,
                        TotalOutFeatures(metadata));
    const TensorView& input = context.inputs[0];
    const MutableTensorView& query = context.outputs[0];
    const MutableTensorView& key = context.outputs[1];
    const MutableTensorView& value = context.outputs[2];

    if (!input.is_valid() || !query.is_valid() || !key.is_valid() || !value.is_valid()) {
        return Status::InvalidArgument(
                "QkvLinearW16KernelEntry requires valid TensorViews");
    }

    if (input.dtype() != DataType::Float32() || query.dtype() != DataType::Float32() ||
        key.dtype() != DataType::Float32() || value.dtype() != DataType::Float32()) {
        return Status::InvalidArgument(
                "QkvLinearW16KernelEntry requires float32 input and outputs");
    }

    const int32_t rank = input.rank();
    if (rank < 1 || query.rank() != rank || key.rank() != rank || value.rank() != rank) {
        return Status::InvalidArgument(
                "QkvLinearW16KernelEntry requires input and "
                "outputs with matching rank >= 1");
    }

    for (int32_t dim = 0; dim < rank - 1; ++dim) {
        if (query.dim(dim) != input.dim(dim) || key.dim(dim) != input.dim(dim) ||
            value.dim(dim) != input.dim(dim)) {
            return Status::InvalidArgument(
                    "QkvLinearW16KernelEntry requires matching leading dimensions");
        }
    }

    const int64_t in_features = input.dim(rank - 1);
    if (query.dim(rank - 1) != metadata.q_out_features ||
        key.dim(rank - 1) != metadata.k_out_features ||
        value.dim(rank - 1) != metadata.v_out_features) {
        return Status::InvalidArgument(
                "QkvLinearW16KernelEntry outputs do not match QKV feature metadata");
    }

    const DataType weight_dtype = Bfloat ? DataType::BFloat(16) : DataType::Float(16);
    AM_RETURN_IF_ERROR(ValidateIdentityPackedWeight(
            *context.packed_weight, std::array{total_out_features, in_features},
            "QkvLinearW16KernelEntry", weight_dtype));

    AM_ASSIGN_OR_RETURN(const int64_t row_count,
                        ComputeFlattenedRowCount(input, "QkvLinearW16KernelEntry"));
    if (row_count == 0) {
        ::new (params_buffer) QkvLinearA32W16KernelArgs{
                .weight_dtype = weight_dtype,
                .row_count = 0,
                .in_features = in_features,
                .q_out_features = metadata.q_out_features,
                .k_out_features = metadata.k_out_features,
                .v_out_features = metadata.v_out_features,
        };
        return Status::Ok();
    }

    if ((metadata.q_out_features != 0 && reinterpret_cast<std::uintptr_t>(query.data()) % alignof(float) != 0) ||
        (metadata.k_out_features != 0 && reinterpret_cast<std::uintptr_t>(key.data()) % alignof(float) != 0) ||
        (metadata.v_out_features != 0 && reinterpret_cast<std::uintptr_t>(value.data()) % alignof(float) != 0) ||
        (total_out_features != 0 && in_features != 0 && reinterpret_cast<std::uintptr_t>(input.data()) % alignof(float) != 0)) {
        return Status::InvalidArgument(
                "QkvLinearW16 requires naturally aligned float32 input/output data");
    }

    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis query_analysis,
                        AnalyzeRowwiseView(query, "QkvLinearW16KernelEntry q output"));
    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis key_analysis,
                        AnalyzeRowwiseView(key, "QkvLinearW16KernelEntry k output"));
    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis value_analysis,
                        AnalyzeRowwiseView(value, "QkvLinearW16KernelEntry v output"));
    AM_RETURN_IF_ERROR(ValidateRowwiseOutputLayout(
            "QkvLinearW16KernelEntry q output", query_analysis));
    AM_RETURN_IF_ERROR(ValidateRowwiseOutputLayout(
            "QkvLinearW16KernelEntry k output", key_analysis));
    AM_RETURN_IF_ERROR(ValidateRowwiseOutputLayout(
            "QkvLinearW16KernelEntry v output", value_analysis));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinearW16", query_analysis.footprint(), "q output",
            key_analysis.footprint(), "k output"));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinearW16", query_analysis.footprint(), "q output",
            value_analysis.footprint(), "v output"));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinearW16", key_analysis.footprint(), "k output",
            value_analysis.footprint(), "v output"));

    QkvLinearA32W16KernelArgs args{
            .weight_dtype = weight_dtype,
            .query = query.data<float>(),
            .key = key.data<float>(),
            .value = value.data<float>(),
            .row_count = row_count,
            .in_features = in_features,
            .q_out_features = metadata.q_out_features,
            .k_out_features = metadata.k_out_features,
            .v_out_features = metadata.v_out_features,
            .query_row_stride = query_analysis.row_stride(),
            .query_col_stride = query_analysis.column_stride(),
            .key_row_stride = key_analysis.row_stride(),
            .key_col_stride = key_analysis.column_stride(),
            .value_row_stride = value_analysis.row_stride(),
            .value_col_stride = value_analysis.column_stride(),
    };

    if (in_features == 0 || total_out_features == 0) {
        if (in_features == 0 && total_out_features != 0 &&
            ((metadata.q_out_features != 0 &&
              !IsSupportedGemmStridePair(query_analysis.row_stride(), query_analysis.column_stride())) ||
             (metadata.k_out_features != 0 &&
              !IsSupportedGemmStridePair(key_analysis.row_stride(), key_analysis.column_stride())) ||
             (metadata.v_out_features != 0 &&
              !IsSupportedGemmStridePair(value_analysis.row_stride(), value_analysis.column_stride())))) {
            return Status::InvalidArgument(
                    "QkvLinearW16 requires one unit stride per accessed operand");
        }
        ::new (params_buffer) QkvLinearA32W16KernelArgs(args);
        return Status::Ok();
    }

    if (input.data() == nullptr ||
        (metadata.q_out_features != 0 && query.data() == nullptr) ||
        (metadata.k_out_features != 0 && key.data() == nullptr) ||
        (metadata.v_out_features != 0 && value.data() == nullptr) ||
        context.packed_weight->data == nullptr) {
        return Status::InvalidArgument(
                "QkvLinearW16KernelEntry requires non-null data for non-empty tensors");
    }

    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis input_analysis,
                        AnalyzeRowwiseView(input, "QkvLinearW16KernelEntry input"));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinearW16", query_analysis.footprint(), "q output",
            input_analysis.footprint(), "input"));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinearW16", key_analysis.footprint(), "k output",
            input_analysis.footprint(), "input"));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinearW16", value_analysis.footprint(), "v output",
            input_analysis.footprint(), "input"));

    if (!std::in_range<int64_t>(context.packed_weight->nbytes)) {
        return Status::Overflow(
                "QkvLinearW16KernelEntry packed storage size exceeds int64_t");
    }

    AM_ASSIGN_OR_RETURN(
            const ByteAddrRange packed_range,
            BuildContiguousByteRange(context.packed_weight->data,
                                     static_cast<int64_t>(context.packed_weight->nbytes),
                                     size_t{1}, "QkvLinearW16KernelEntry packed weight"));
    for (const auto& [footprint, role]: std::array{
                 std::pair{query_analysis.footprint(), "q output"},
                 std::pair{key_analysis.footprint(), "k output"},
                 std::pair{value_analysis.footprint(), "v output"}}) {
        AM_RETURN_IF_ERROR(ValidateRowwiseDisjointFromContiguous(
                "CPU QkvLinearW16", footprint, role, packed_range,
                "packed weight"));
    }
    if (!IsSupportedGemmStridePair(input_analysis.row_stride(), input_analysis.column_stride()) ||
        (metadata.q_out_features != 0 &&
         !IsSupportedGemmStridePair(query_analysis.row_stride(), query_analysis.column_stride())) ||
        (metadata.k_out_features != 0 &&
         !IsSupportedGemmStridePair(key_analysis.row_stride(), key_analysis.column_stride())) ||
        (metadata.v_out_features != 0 &&
         !IsSupportedGemmStridePair(value_analysis.row_stride(), value_analysis.column_stride()))) {
        return Status::InvalidArgument(
                "QkvLinearW16 requires one unit stride per accessed operand");
    }

    int64_t key_weight_offset = 0;
    int64_t value_weight_row = 0;
    int64_t value_weight_offset = 0;
    if (CheckOverflowMul(metadata.q_out_features, in_features, &key_weight_offset) ||
        CheckOverflowAdd(metadata.q_out_features, metadata.k_out_features,
                         &value_weight_row) ||
        CheckOverflowMul(value_weight_row, in_features, &value_weight_offset)) {
        return Status::Overflow(
                "QkvLinearW16KernelEntry packed weight offsets overflow int64_t");
    }

    size_t key_weight_bytes = 0;
    size_t value_weight_bytes = 0;
    if (CheckOverflowMul(static_cast<size_t>(key_weight_offset), sizeof(uint16_t),
                         &key_weight_bytes) ||
        CheckOverflowMul(static_cast<size_t>(value_weight_offset), sizeof(uint16_t),
                         &value_weight_bytes)) {
        return Status::Overflow(
                "QkvLinearW16KernelEntry packed weight byte offsets overflow size_t");
    }

    args.input = input.data<float>();
    const auto* packed_data = static_cast<const std::byte*>(context.packed_weight->data);
    args.q_weight = packed_data;
    args.k_weight = packed_data + key_weight_bytes;
    args.v_weight = packed_data + value_weight_bytes;
    args.input_row_stride = input_analysis.row_stride();
    args.input_col_stride = input_analysis.column_stride();
    ::new (params_buffer) QkvLinearA32W16KernelArgs(args);
    return Status::Ok();
}

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
Status BuildQkvLinearF32BpanelArgs(
        const KernelParamsBuildContext& context,
        void* params_buffer) noexcept {
    if (context.inputs.size() != 1U || context.outputs.size() != 3U ||
        !context.packed_weight.has_value()) {
        return Status::InvalidArgument(
                "Packed QkvLinear requires one activation, "
                "three outputs, and an artifact");
    }

    AM_ASSIGN_OR_RETURN(const QkvLinearF32KernelMetadata metadata,
                        ReadMetadata(context.attrs));
    AM_ASSIGN_OR_RETURN(const int64_t total_n, TotalOutFeatures(metadata));
    const TensorView& input = context.inputs[0];
    const MutableTensorView& query = context.outputs[0];
    const MutableTensorView& key = context.outputs[1];
    const MutableTensorView& value = context.outputs[2];
    if (!input.is_valid() || !query.is_valid() || !key.is_valid() ||
        !value.is_valid() || input.dtype() != DataType::Float32() ||
        query.dtype() != DataType::Float32() || key.dtype() != DataType::Float32() ||
        value.dtype() != DataType::Float32()) {
        return Status::InvalidArgument(
                "Packed QkvLinear requires valid float32 activation and outputs");
    }

    const int32_t rank = input.rank();
    if (rank < 1 || query.rank() != rank || key.rank() != rank || value.rank() != rank) {
        return Status::InvalidArgument(
                "Packed QkvLinear requires matching input/output rank >= 1");
    }

    for (int32_t dim = 0; dim < rank - 1; ++dim) {
        if (query.dim(dim) != input.dim(dim) || key.dim(dim) != input.dim(dim) ||
            value.dim(dim) != input.dim(dim)) {
            return Status::InvalidArgument(
                    "Packed QkvLinear requires matching leading dimensions");
        }
    }

    const int64_t in_features = input.dim(rank - 1);
    if (query.dim(rank - 1) != metadata.q_out_features ||
        key.dim(rank - 1) != metadata.k_out_features ||
        value.dim(rank - 1) != metadata.v_out_features) {
        return Status::InvalidArgument(
                "Packed QkvLinear outputs do not match metadata");
    }

    AM_RETURN_IF_ERROR(ValidateBPanelF32PackedWeight(
            *context.packed_weight, std::array{total_n, in_features},
            "QkvLinearKernelEntry"));
    AM_ASSIGN_OR_RETURN(const int64_t row_count,
                        ComputeFlattenedRowCount(input, "QkvLinearKernelEntry"));
    AM_RETURN_IF_ERROR(ValidateF32GemmAlignment(context.inputs, context.outputs, "Packed QkvLinear"));
    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis q_analysis,
                        AnalyzeRowwiseView(query, "QkvLinearKernelEntry q output"));
    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis k_analysis,
                        AnalyzeRowwiseView(key, "QkvLinearKernelEntry k output"));
    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis v_analysis,
                        AnalyzeRowwiseView(value, "QkvLinearKernelEntry v output"));
    AM_RETURN_IF_ERROR(ValidateRowwiseOutputLayout(
            "QkvLinearKernelEntry q output", q_analysis));
    AM_RETURN_IF_ERROR(ValidateRowwiseOutputLayout(
            "QkvLinearKernelEntry k output", k_analysis));
    AM_RETURN_IF_ERROR(ValidateRowwiseOutputLayout(
            "QkvLinearKernelEntry v output", v_analysis));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinear", q_analysis.footprint(), "q output",
            k_analysis.footprint(), "k output"));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinear", q_analysis.footprint(), "q output",
            v_analysis.footprint(), "v output"));
    AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
            "CPU QkvLinear", k_analysis.footprint(), "k output",
            v_analysis.footprint(), "v output"));

    const int64_t n_blocks = total_n / kCpuBPanelF32Kc512Nr16NR +
                             (total_n % kCpuBPanelF32Kc512Nr16NR != 0);
    const auto* const packed_data = static_cast<const std::byte*>(context.packed_weight->data);
    const auto build_gemm = [&](const MutableTensorView& output,
                                const RowwiseViewAnalysis& output_analysis,
                                int64_t output_n,
                                int64_t n_offset) {
        return PackedGemmF32Args{
                .gemm = GemmArgs{
                        .a = static_cast<const std::byte*>(input.data()),
                        .c = static_cast<std::byte*>(output.data()),
                        .m = row_count,
                        .n = output_n,
                        .k = in_features,
                        .c_m_stride = output_analysis.row_stride(),
                        .c_n_stride = output_analysis.column_stride(),
                },
                .packed_b = packed_data,
                .packed_nbytes = context.packed_weight->nbytes,
                .logical_n = total_n,
                .logical_k = in_features,
                .weight_n_offset = n_offset,
                .n_blocks = n_blocks,
        };
    };

    QkvLinearA32W32PackedBKernelArgs args{
            .query = build_gemm(query, q_analysis, metadata.q_out_features, 0),
            .key = build_gemm(key, k_analysis, metadata.k_out_features,
                              metadata.q_out_features),
            .value = build_gemm(
                    value, v_analysis, metadata.v_out_features,
                    metadata.q_out_features + metadata.k_out_features),
    };

    if (row_count == 0 || total_n == 0 || in_features == 0) {
        ::new (params_buffer) QkvLinearA32W32PackedBKernelArgs(args);
        return Status::Ok();
    }

    if (input.data() == nullptr ||
        (metadata.q_out_features != 0 && query.data() == nullptr) ||
        (metadata.k_out_features != 0 && key.data() == nullptr) ||
        (metadata.v_out_features != 0 && value.data() == nullptr)) {
        return Status::InvalidArgument(
                "Packed QkvLinear requires non-null data for non-empty tensors");
    }

    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis input_analysis,
                        AnalyzeRowwiseView(input, "QkvLinearKernelEntry input"));
    for (const auto& [footprint, role]: std::array{
                 std::pair{q_analysis.footprint(), "q output"},
                 std::pair{k_analysis.footprint(), "k output"},
                 std::pair{v_analysis.footprint(), "v output"}}) {
        AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
                "CPU QkvLinear", footprint, role,
                input_analysis.footprint(), "input"));
    }

    if (!std::in_range<int64_t>(context.packed_weight->nbytes)) {
        return Status::Overflow(
                "QkvLinearKernelEntry packed storage size exceeds int64_t");
    }

    AM_ASSIGN_OR_RETURN(const ByteAddrRange packed_range,
                        BuildContiguousByteRange(
                                context.packed_weight->data,
                                static_cast<int64_t>(context.packed_weight->nbytes),
                                size_t{1}, "QkvLinearKernelEntry packed weight"));
    for (const auto& [footprint, role]: std::array{
                 std::pair{q_analysis.footprint(), "q output"},
                 std::pair{k_analysis.footprint(), "k output"},
                 std::pair{v_analysis.footprint(), "v output"}}) {
        AM_RETURN_IF_ERROR(ValidateRowwiseDisjointFromContiguous(
                "CPU QkvLinear", footprint, role, packed_range,
                "packed weight"));
    }

    if (row_count > 0) {
        if (!IsSupportedGemmStridePair(input_analysis.row_stride(),
                                       input_analysis.column_stride())) {
            return Status::InvalidArgument(
                    "QkvLinear requires one unit input stride per operand");
        }
        const auto patch_input = [&](PackedGemmF32Args& packed) {
            packed.gemm.a_m_stride = input_analysis.row_stride();
            packed.gemm.a_k_stride = input_analysis.column_stride();
        };
        patch_input(args.query);
        patch_input(args.key);
        patch_input(args.value);
    }
    ::new (params_buffer) QkvLinearA32W32PackedBKernelArgs(args);
    return Status::Ok();
}

Status QkvLinearF32PackedBEntry(const KernelContext& context) noexcept {
    const auto* args =
            static_cast<const QkvLinearA32W32PackedBKernelArgs*>(context.kernel_params);
    AM_DCHECK(args != nullptr);
    return RunQkvLinearF32PackedB(*args);
}
#endif

Status BuildQkvLinearF32Metadata(const OpParams& params,
                                 std::vector<std::byte>& attrs) {
    const auto* qkv_params = std::get_if<QkvLinearParams>(&params);
    if (qkv_params == nullptr || qkv_params->has_bias) {
        return Status::InvalidArgument(
                "CPU QkvLinear kernel requires no-bias QkvLinearParams");
    }

    const QkvLinearF32KernelMetadata metadata{
            .q_out_features = qkv_params->q_out_features,
            .k_out_features = qkv_params->k_out_features,
            .v_out_features = qkv_params->v_out_features,
    };

    AM_RETURN_IF_ERROR(TotalOutFeatures(metadata).status());
    const auto bytes = std::as_bytes(std::span{&metadata, size_t{1}});
    attrs.assign(bytes.begin(), bytes.end());
    return Status::Ok();
}

Status QkvLinearF32ScalarEntry(const KernelContext& ctx) noexcept {
    const auto* args = static_cast<const QkvLinearA32W32KernelArgs*>(ctx.kernel_params);
    AM_DCHECK(args != nullptr);
    return RunQkvLinearF32Scalar(*args);
}

Status QkvLinearF32W16ReferenceEntry(const KernelContext& ctx) noexcept {
    const auto* args = static_cast<const QkvLinearA32W16KernelArgs*>(ctx.kernel_params);
    AM_DCHECK(args != nullptr);
    return RunQkvLinearF32W16Reference(*args);
}

} // namespace

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
Status RunQkvLinearF32PackedB(const QkvLinearA32W32PackedBKernelArgs& args) noexcept {
    AM_RETURN_IF_ERROR(RunGemmA32B32PackedB(args.query));
    AM_RETURN_IF_ERROR(RunGemmA32B32PackedB(args.key));
    return RunGemmA32B32PackedB(args.value);
}
#endif

static_assert(std::is_trivially_copyable_v<QkvLinearF32KernelMetadata>);
static_assert(std::is_trivially_destructible_v<QkvLinearA32W32KernelArgs>);
static_assert(sizeof(QkvLinearA32W32KernelArgs) <= kMaxKernelParamsSize);
static_assert(alignof(QkvLinearA32W32KernelArgs) <= alignof(std::max_align_t));
static_assert(std::is_trivially_copyable_v<QkvLinearA32W32BoundArgs>);
static_assert(sizeof(QkvLinearA32W32BoundArgs) <= kMaxKernelParamsSize);
static_assert(alignof(QkvLinearA32W32BoundArgs) <= alignof(std::max_align_t));

AM_REGISTER_KERNEL(
        CpuQkvLinearF32Scalar,
        KernelDef{
                .op_type = OpType::kQkvLinear,
                .selector = KernelSelector{
                        .device_type = DeviceType::kCPU,
                        .act_dtype = DataType::Float32(),
                        .output_dtype = DataType::Float32(),
                        .weight_dtype = DataType::Float32(),
                        .weight_format = WeightFormat::kPacked,
                        .phase = ExecPhase::kBoth,
                },
                .packing_recipe = CpuIdentityPackingRecipe(),
                .kernel_func = &QkvLinearF32ScalarEntry,
                .priority = 10,
                .params_size = sizeof(QkvLinearA32W32KernelArgs),
                .params_builder = &BuildQkvLinearF32IdentityArgs,
                .metadata_builder = &BuildQkvLinearF32Metadata,
                .name = "cpu::qkv_linear_f32_w32_scalar"})

static_assert(std::is_trivially_destructible_v<QkvLinearA32W16KernelArgs>);
static_assert(sizeof(QkvLinearA32W16KernelArgs) <= kMaxKernelParamsSize);
static_assert(alignof(QkvLinearA32W16KernelArgs) <= alignof(std::max_align_t));

AM_REGISTER_KERNEL(
        CpuQkvLinearF32F16Reference,
        KernelDef{
                .op_type = OpType::kQkvLinear,
                .selector = KernelSelector{
                        .device_type = DeviceType::kCPU,
                        .act_dtype = DataType::Float32(),
                        .output_dtype = DataType::Float32(),
                        .weight_dtype = DataType::Float(16),
                        .weight_format = WeightFormat::kPacked,
                        .phase = ExecPhase::kBoth,
                },
                .packing_recipe = CpuIdentityPackingRecipe(),
                .kernel_func = &QkvLinearF32W16ReferenceEntry,
                .priority = 10,
                .params_size = sizeof(QkvLinearA32W16KernelArgs),
                .params_builder = &BuildQkvLinearF32W16ReferenceArgs<false>,
                .metadata_builder = &BuildQkvLinearF32Metadata,
                .name = "cpu::qkv_linear_f32_wf16_reference"})

AM_REGISTER_KERNEL(
        CpuQkvLinearF32Bf16Reference,
        KernelDef{
                .op_type = OpType::kQkvLinear,
                .selector = KernelSelector{
                        .device_type = DeviceType::kCPU,
                        .act_dtype = DataType::Float32(),
                        .output_dtype = DataType::Float32(),
                        .weight_dtype = DataType::BFloat(16),
                        .weight_format = WeightFormat::kPacked,
                        .phase = ExecPhase::kBoth,
                },
                .packing_recipe = CpuIdentityPackingRecipe(),
                .kernel_func = &QkvLinearF32W16ReferenceEntry,
                .priority = 10,
                .params_size = sizeof(QkvLinearA32W16KernelArgs),
                .params_builder = &BuildQkvLinearF32W16ReferenceArgs<true>,
                .metadata_builder = &BuildQkvLinearF32Metadata,
                .name = "cpu::qkv_linear_f32_wbf16_reference"})


#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
static_assert(std::is_trivially_destructible_v<QkvLinearA32W32PackedBKernelArgs>);
static_assert(sizeof(QkvLinearA32W32PackedBKernelArgs) <= kMaxKernelParamsSize);
static_assert(alignof(QkvLinearA32W32PackedBKernelArgs) <= alignof(std::max_align_t));

AM_REGISTER_KERNEL(
        CpuQkvLinearF32PackedBpanelCandidate,
        KernelDef{
                .op_type = OpType::kQkvLinear,
                .selector = KernelSelector{
                        .device_type = DeviceType::kCPU,
                        .act_dtype = DataType::Float32(),
                        .output_dtype = DataType::Float32(),
                        .weight_dtype = DataType::Float32(),
                        .weight_format = WeightFormat::kPacked,
                        .phase = ExecPhase::kBoth,
                },
                .packing_recipe = cpu::CpuBPanelF32Kc512Nr16Recipe(),
                .cpu_requirements = CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}),
                .kernel_func = &QkvLinearF32PackedBEntry,
                .priority = 10,
                .params_size = sizeof(QkvLinearA32W32PackedBKernelArgs),
                .params_builder = &BuildQkvLinearF32BpanelArgs,
                .metadata_builder = &BuildQkvLinearF32Metadata,
                .name = "cpu::qkv_linear_f32_w32_packed_bpanel_candidate"})
#endif


namespace {

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
Status QkvLinearF32BoundEntry(const KernelContext& ctx) noexcept {
    const auto* args = static_cast<const QkvLinearA32W32BoundArgs*>(ctx.kernel_params);
    AM_DCHECK(args != nullptr);
    return RunQkvLinearF32Bound(*args);
}
#endif
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
Status QkvLinearF32Bf16Avx2FmaEntry(const KernelContext& ctx) noexcept {
    const auto* args = static_cast<const QkvLinearA32W16KernelArgs*>(ctx.kernel_params);
    AM_DCHECK(args != nullptr);
    return RunQkvLinearF32Bf16Avx2Fma(*args);
}
#endif
#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
Status QkvLinearF32F16Avx2FmaEntry(const KernelContext& ctx) noexcept {
    const auto* args = static_cast<const QkvLinearA32W16KernelArgs*>(ctx.kernel_params);
    AM_DCHECK(args != nullptr);
    return RunQkvLinearF32F16Avx2Fma(*args);
}
#endif

KernelDef QkvLinearOptimizedDef(DataType weight_dtype, KernelFunc entry,
                                KernelParamsBuilder builder, size_t params_size,
                                CpuFeatureSet requirements,
                                std::string_view name) {
    return KernelDef{
            .op_type = OpType::kQkvLinear,
            .selector = KernelSelector{
                    .device_type = DeviceType::kCPU,
                    .act_dtype = DataType::Float32(),
                    .output_dtype = DataType::Float32(),
                    .weight_dtype = weight_dtype,
                    .weight_format = WeightFormat::kPacked,
                    .phase = ExecPhase::kBoth,
            },
            .packing_recipe = CpuIdentityPackingRecipe(),
            .cpu_requirements = requirements,
            .kernel_func = entry,
            .priority = 20,
            .params_size = params_size,
            .params_builder = builder,
            .metadata_builder = &BuildQkvLinearF32Metadata,
            .name = name,
    };
}

} // namespace

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
AM_REGISTER_KERNEL(
        CpuQkvLinearF32Avx2Optimized,
        (QkvLinearOptimizedDef(DataType::Float32(), &QkvLinearF32BoundEntry,
                               &BuildQkvLinearF32BoundArgs, sizeof(QkvLinearA32W32BoundArgs),
                               CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}),
                               "cpu::qkv_linear_f32_w32_avx2_fma")))
#endif

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
AM_REGISTER_KERNEL(
        CpuQkvLinearBf16Avx2Optimized,
        (QkvLinearOptimizedDef(DataType::BFloat(16), &QkvLinearF32Bf16Avx2FmaEntry,
                               &BuildQkvLinearF32W16ReferenceArgs<true>,
                               sizeof(QkvLinearA32W16KernelArgs),
                               CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}),
                               "cpu::qkv_linear_f32_wbf16_avx2_fma")))
#endif

#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
AM_REGISTER_KERNEL(
        CpuQkvLinearF16Avx2Optimized,
        (QkvLinearOptimizedDef(DataType::Float(16), &QkvLinearF32F16Avx2FmaEntry,
                               &BuildQkvLinearF32W16ReferenceArgs<false>,
                               sizeof(QkvLinearA32W16KernelArgs),
                               CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma, CpuFeature::kF16c}),
                               "cpu::qkv_linear_f32_wf16_avx2_fma")))
#endif

} // namespace aethermind::cpu::detail
