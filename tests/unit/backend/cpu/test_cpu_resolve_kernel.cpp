#include "aethermind/backend/cpu/cpu_backend.h"
#include "aethermind/backend/cpu/cpu_packed_weight_layout.h"
#include "aethermind/backend/kernel_context.h"
#include "aethermind/backend/kernel_types.h"
#include "aethermind/base/macros.h"
#include "aethermind/base/tensor_view.h"
#include "aethermind/operators/op_params.h"
#include "backend/cpu/kernels/rmsnorm/rmsnorm_internal.h"
#include "backend/cpu/kernels/test_cpu_linear_optimized_helpers.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace {

using namespace aethermind;

KernelSelector MakeCpuSelector(ExecPhase phase = ExecPhase::kBoth) {
    return KernelSelector{
            .device_type = DeviceType::kCPU,
            .act_dtype = DataType::Float32(),
            .output_dtype = DataType::Float32(),
            .weight_dtype = DataType::Float32(),
            .weight_format = WeightFormat::kPlain,
            .phase = phase,
    };
}

TEST(CpuPrepareKernel, RegisteredKeyReturnsPreparedKernel) {
    CpuBackend backend;

    const StatusOr<ResolvedKernel> resolved = backend.PrepareKernel(
            OpType::kRmsNorm, MakeCpuSelector(), OpParams{RmsNormParams{.eps = 1.0e-5F}});

    ASSERT_TRUE(resolved.ok()) << resolved.status().ToString();
    EXPECT_NE(resolved->fn, nullptr);
    EXPECT_EQ(resolved->op_type, OpType::kRmsNorm);
    EXPECT_EQ(resolved->attrs.size(), sizeof(float));
    EXPECT_TRUE(resolved->workspace_requirement.empty());
    EXPECT_EQ(resolved->workspace_requirement.alignment, 64U);
}

TEST(CpuPrepareKernel, LinearKeyReturnsConfiguredPreparedKernel) {
    CpuBackend backend;

    const StatusOr<ResolvedKernel> resolved = backend.PrepareKernel(
            OpType::kLinear, MakeCpuSelector(), OpParams{LinearParams{}});

    ASSERT_TRUE(resolved.ok()) << resolved.status().ToString();
    EXPECT_EQ(resolved->name, test::ExpectedA32ProjectionKernelName(OpType::kLinear, DataType::Float32()));
}

TEST(CpuPrepareKernel, RejectsInvalidKernelMetadata) {
    CpuBackend backend;

    const StatusOr<ResolvedKernel> resolved = backend.PrepareKernel(
            OpType::kRmsNorm, MakeCpuSelector(), OpParams{RmsNormParams{.eps = 0.0F}});

    EXPECT_FALSE(resolved.ok());
    EXPECT_EQ(resolved.status(), StatusCode::kInvalidArgument);
}

TEST(CpuPrepareKernel, DebugRegistryIsExposedForInspection) {
    CpuBackend backend;
    EXPECT_NE(backend.TryGetKernelRegistryForDebug(), nullptr);
}

TEST(CpuPrepareKernel, PreparedKernelCanBeInvoked) {
    CpuBackend backend;
    const StatusOr<ResolvedKernel> resolved = backend.PrepareKernel(
            OpType::kRmsNorm, MakeCpuSelector(), OpParams{RmsNormParams{.eps = 1.0e-5F}});
    ASSERT_TRUE(resolved.ok()) << resolved.status().ToString();

    const float input[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    const float weight[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    float output[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    const int64_t io_shape[2] = {1, 4};
    const int64_t io_strides[2] = {4, 1};
    const int64_t w_shape[1] = {4};
    const int64_t w_strides[1] = {1};

    // The params builder prepares compute-ready args once, mirroring what
    // PrepareExecutionBindings does for a PreparedExecutionBindings-owned arena slot.
    alignas(std::max_align_t) std::array<std::byte, kMaxKernelParamsSize> storage{};
    const std::array<TensorView, 2> inputs{
            TensorView{input, DataType::Float32(), io_shape, io_strides},
            TensorView{weight, DataType::Float32(), w_shape, w_strides},
    };
    const std::array<MutableTensorView, 1> outputs{
            MutableTensorView{output, DataType::Float32(), io_shape, io_strides},
    };
    const Status build_status = resolved->params_builder(
            KernelParamsBuildContext{
                    .inputs = inputs,
                    .outputs = outputs,
                    .attrs = resolved->attrs,
            },
            storage.data());
    ASSERT_TRUE(build_status.ok()) << build_status.ToString();

    const Status status = resolved->fn(KernelContext{
            .workspace_binding = {},
            .kernel_params = storage.data(),
            .attrs = resolved->attrs,
    });
    EXPECT_TRUE(status.ok()) << status.ToString();
    EXPECT_NEAR(output[0], 0.365148, 1e-5);
}


struct GemmBindingCase {
    const char* name;
    OpType op;
    PackingLayout layout;
    size_t output_count;
};

class F32GemmAlignment : public testing::TestWithParam<GemmBindingCase> {
protected:
    size_t OutputCount() const { return GetParam().output_count; }
    bool HasPlainWeights() const { return GetParam().layout == PackingLayout::kNone; }

    Status Bind(size_t input_offset, size_t weight_offset, std::array<size_t, 3> output_offsets,
                int64_t rows = 1, int64_t inner = 9,
                std::array<int64_t, 3> features = {1, 1, 1}) {
        const auto& binding = GetParam();
        const OpType op = binding.op;
        const PackingLayout layout = binding.layout;
        const auto dtype = DataType::Float32();
        const bool bpanel = layout == cpu::kCpuBPanelF32Kc512Nr16Layout;
        const KernelSelector selector{
                .device_type = DeviceType::kCPU,
                .act_dtype = dtype,
                .output_dtype = dtype,
                .weight_dtype = dtype,
                .weight_format = HasPlainWeights() ? WeightFormat::kPlain : WeightFormat::kPacked,
                .phase = ExecPhase::kBoth,
        };

        OpParams attrs = LinearParams{};
        switch (op) {
            case OpType::kMatMul:
                attrs = MatMulParams{.transpose_rhs = true};
                break;
            case OpType::kQkvLinear:
                attrs = QkvLinearParams{.q_out_features = features[0], .k_out_features = features[1], .v_out_features = features[2]};
                break;
            case OpType::kGateUpLinear:
                attrs = GateUpLinearParams{.gate_out_features = features[0], .up_out_features = features[1]};
                break;
            default:
                break;
        }

        int64_t total_features = 0;
        std::array<std::array<int64_t, 2>, 3> output_shapes{};
        std::array<std::array<int64_t, 2>, 3> output_strides{};
        std::array<MutableTensorView, 3> outputs;
        for (size_t i = 0; i < OutputCount(); ++i) {
            total_features += features[i];
            output_shapes[i] = {rows, features[i]};
            output_strides[i] = {std::max(features[i], int64_t{1}), 1};
            outputs[i] = MutableTensorView(outputs_[i].data() + output_offsets[i], dtype, output_shapes[i], output_strides[i]);
        }
        const int64_t input_shape[]{rows, inner};
        const int64_t weight_shape[]{total_features, inner};
        const int64_t input_strides[]{std::max(inner, int64_t{1}), 1};
        const std::array inputs{
                TensorView(input_.data() + input_offset, dtype, input_shape, input_strides),
                TensorView(weights_.data() + weight_offset, dtype, weight_shape, input_strides),
        };
        KernelParamsBuildContext context{
                .inputs = std::span{inputs}.first(HasPlainWeights() ? 2 : 1),
                .outputs = std::span{outputs}.first(OutputCount()),
        };
        if (!HasPlainWeights()) {
            const auto recipe = bpanel ? cpu::CpuBPanelF32Kc512Nr16Recipe() : CpuIdentityPackingRecipe();
            constexpr size_t panel_elements = cpu::kCpuBPanelF32Kc512Nr16KC * cpu::kCpuBPanelF32Kc512Nr16NR;
            alignas(cpu::kCpuBPanelF32Kc512Nr16Alignment) static constexpr std::array<float, panel_elements> panel{};
            const size_t nbytes = bpanel && total_features != 0 && inner != 0
                                          ? sizeof(panel)
                                          : static_cast<size_t>(total_features * inner) * sizeof(float);
            context.packed_weight = PackedWeightView{
                    .data = bpanel ? static_cast<const void*>(panel.data()) : weights_.data(),
                    .nbytes = nbytes,
                    .logical_dtype = dtype,
                    .logical_shape = weight_shape,
                    .recipe_layout = recipe.layout,
                    .recipe_alignment = recipe.alignment,
                    .alignment = recipe.alignment,
            };
        }

        alignas(std::max_align_t) std::array<std::byte, kMaxKernelParamsSize> params{};
        if (bpanel) {
            KernelRegistry& registry = KernelRegistry::Global();
            AM_RETURN_IF_ERROR(registry.Freeze());
            AM_ASSIGN_OR_RETURN(const auto descriptors, registry.FindByOpType(op));
            const auto candidate = std::ranges::find_if(descriptors, [&](const KernelDef* descriptor) {
                return descriptor->selector == selector && descriptor->packing_recipe.layout == layout;
            });
            if (candidate == descriptors.end()) {
                return Status::NotFound("F32 B-panel candidate descriptor is not registered");
            }
            std::vector<std::byte> metadata;
            if ((*candidate)->metadata_builder != nullptr) {
                AM_RETURN_IF_ERROR((*candidate)->metadata_builder(attrs, metadata));
            }
            context.attrs = metadata;
            return (*candidate)->params_builder(context, params.data());
        }

        CpuBackend backend;
        AM_ASSIGN_OR_RETURN(const auto kernel, backend.PrepareKernel(op, selector, attrs));
        context.attrs = kernel.attrs;
        return kernel.params_builder(context, params.data());
    }

private:
    alignas(64) std::array<std::byte, 64> input_{};
    alignas(64) std::array<std::byte, 128> weights_{};
    alignas(64) std::array<std::array<std::byte, 64>, 3> outputs_{};
};

TEST_P(F32GemmAlignment, RejectsMisalignedAccessedOperands) {
    EXPECT_EQ(Bind(1, 0, {}), StatusCode::kInvalidArgument);
    if (HasPlainWeights()) {
        EXPECT_EQ(Bind(0, 1, {}), StatusCode::kInvalidArgument);
    }
    for (size_t i = 0; i < OutputCount(); ++i) {
        SCOPED_TRACE(i);
        std::array<size_t, 3> offsets{};
        offsets[i] = 1;
        EXPECT_EQ(Bind(0, 0, offsets), StatusCode::kInvalidArgument);
    }
}

TEST_P(F32GemmAlignment, ZeroInnerDimensionChecksOutputAlignment) {
    const Status bound = Bind(1, 1, {}, 1, 0);
    EXPECT_TRUE(bound.ok()) << bound.ToString();
    for (size_t i = 0; i < OutputCount(); ++i) {
        SCOPED_TRACE(i);
        std::array<size_t, 3> offsets{};
        offsets[i] = 1;
        EXPECT_EQ(Bind(1, 1, offsets, 1, 0), StatusCode::kInvalidArgument);
    }
}

TEST_P(F32GemmAlignment, EmptyOutputIgnoresUnusedAddresses) {
    const Status zero_rows = Bind(1, 1, {1, 1, 1}, 0);
    EXPECT_TRUE(zero_rows.ok()) << zero_rows.ToString();
    const Status zero_columns = Bind(1, 1, {1, 1, 1}, 1, 9, {0, 0, 0});
    EXPECT_TRUE(zero_columns.ok()) << zero_columns.ToString();
    if (OutputCount() > 1) {
        const Status empty_first_split = Bind(0, 0, {1, 0, 0}, 1, 9, {0, 1, 1});
        EXPECT_TRUE(empty_first_split.ok()) << empty_first_split.ToString();
    }
}

TEST_P(F32GemmAlignment, AcceptsNaturalAlignmentWithoutSimdAlignment) {
    constexpr size_t offset = alignof(float);
    const Status bound = Bind(offset, offset, {offset, offset, offset});
    EXPECT_TRUE(bound.ok()) << bound.ToString();
}

constexpr GemmBindingCase kGemmBindings[]{
        {"MatMul", OpType::kMatMul, PackingLayout::kNone, 1},
        {"PlainLinear", OpType::kLinear, PackingLayout::kNone, 1},
        {"IdentityLinear", OpType::kLinear, PackingLayout::kCpuIdentity, 1},
        {"IdentityQkv", OpType::kQkvLinear, PackingLayout::kCpuIdentity, 3},
        {"IdentityGateUp", OpType::kGateUpLinear, PackingLayout::kCpuIdentity, 2},
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
        {"BpanelLinear", OpType::kLinear, cpu::kCpuBPanelF32Kc512Nr16Layout, 1},
        {"BpanelQkv", OpType::kQkvLinear, cpu::kCpuBPanelF32Kc512Nr16Layout, 3},
        {"BpanelGateUp", OpType::kGateUpLinear, cpu::kCpuBPanelF32Kc512Nr16Layout, 2},
#endif
};

INSTANTIATE_TEST_SUITE_P(F32Bindings, F32GemmAlignment, testing::ValuesIn(kGemmBindings),
                         [](const auto& info) { return info.param.name; });

} // namespace
