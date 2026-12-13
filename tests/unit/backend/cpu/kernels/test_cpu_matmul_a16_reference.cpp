#include "aethermind/backend/cpu/cpu_backend.h"
#include "aethermind/compiler/graph_lowering.h"
#include "aethermind/dtypes/bfloat16.h"
#include "aethermind/dtypes/half.h"
#include "aethermind/execution/execution_plan_builder.h"
#include "aethermind/execution/executor.h"
#include "aethermind/execution/kernel_invoker.h"
#include "aethermind/graph/graph_op_builder.h"
#include "aethermind/runtime/runtime_builder.h"
#include "backend/cpu/kernels/test_fp_environment_helpers.h"
#include "execution/test_execution_binding_helpers.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>

namespace {

using namespace aethermind;

Status RunMatMul(TensorView lhs, TensorView rhs, MutableTensorView output) {
    const CpuBackend backend;
    const auto dtype = lhs.dtype();
    const KernelSelector selector{
            .device_type = DeviceType::kCPU,
            .act_dtype = dtype,
            .output_dtype = dtype,
            .weight_dtype = dtype,
            .weight_format = WeightFormat::kPlain,
            .phase = ExecPhase::kBoth,
    };
    AM_ASSIGN_OR_RETURN(const auto kernel, backend.PrepareKernel(OpType::kMatMul, selector, MatMulParams{}));
    KernelContext context{.attrs = kernel.attrs};
    return BuildAndInvokeKernelForTesting(kernel, context, std::array{lhs, rhs}, std::array{output});
}

template<typename T>
class CPUKernelMatMulA16Reference : public testing::Test {};

using MatMulA16Types = testing::Types<Half, BFloat16>;
TYPED_TEST_SUITE(CPUKernelMatMulA16Reference, MatMulA16Types);

TYPED_TEST(CPUKernelMatMulA16Reference, ExecutesLoweredBroadcastTransposedMatMul) {
    const auto dtype = DataType::Make<TypeParam>();
    constexpr int64_t lhs_shape[] = {2, 1, 1, 3};
    constexpr int64_t rhs_shape[] = {3, 2, 3};
    ModelGraph graph;
    const auto lhs_id = AddInput(graph, {.dtype = dtype, .shape = SymbolicShape(IntArrayView{lhs_shape})}, "lhs");
    const auto rhs_id = AddInput(graph, {.dtype = dtype, .shape = SymbolicShape(IntArrayView{rhs_shape})}, "rhs");
    const auto node = graph.AddNode(OpType::kMatMul, std::nullopt, {lhs_id, rhs_id},
                                    {{.payload = ActivationValue{}, .name = "output"}},
                                    MatMulParams{.transpose_rhs = true});
    ASSERT_TRUE(node.ok()) << node.status().ToString();
    graph.MarkOutput(node->outputs.front());
    const auto lowered = LowerModelGraph(graph);
    ASSERT_TRUE(lowered.ok()) << lowered.status().ToString();
    Runtime runtime = RuntimeBuilder{}.Build();
    const auto plan = ExecutionPlanBuilder::Build(runtime, *lowered);
    ASSERT_TRUE(plan.ok()) << plan.status().ToString();
    ASSERT_EQ(plan->steps().size(), 1U);
    EXPECT_EQ(plan->steps().front().kernel.name,
              dtype.IsFloat16() ? "cpu::matmul_f16_reference" : "cpu::matmul_bf16_reference");

    const std::array<TypeParam, 12> lhs{1.0F, 2.0F, 3.0F, 0.0F, 0.0F, 0.0F,
                                        0.0F, -1.0F, 0.0F, 4.0F, 0.0F, 0.0F};
    const std::array<TypeParam, 18> rhs{
            2.0F, 0.5F, -2.0F, -1.0F, 3.0F, 1.0F, // batch 0
            1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F,   // batch 1
            0.0F, 0.0F, 1.0F, 2.0F, -1.0F, 0.0F,  // batch 2
    };
    constexpr float padding = -77.0F;
    std::array<TypeParam, 24> output;
    output.fill(TypeParam(padding));
    // One unit stride per operand: lhs K stride, rhs K stride and output N
    // stride are all 1; the padded pitches are the leading dimensions.
    constexpr int64_t lhs_strides[] = {7, 7, 7, 1};
    constexpr int64_t rhs_strides[] = {6, 3, 1};
    constexpr int64_t output_shape[] = {2, 3, 1, 2};
    constexpr int64_t output_strides[] = {12, 4, 4, 1};
    test::ExecutionBindingCollector collector(*plan, runtime.GetAllocator(Device::CPU()));
    collector.Set(0, StepTensorBinding{
                             .inputs = {
                                     TensorView{lhs.data(), dtype, lhs_shape, lhs_strides},
                                     TensorView{rhs.data(), dtype, rhs_shape, rhs_strides},
                             },
                             .outputs = {MutableTensorView{output.data(), dtype, output_shape, output_strides}},
                     });
    auto bindings = collector.CreateContext();
    ASSERT_TRUE(bindings.ok()) << bindings.status().ToString();
    const auto status = Executor::Execute(*plan, *bindings);
    ASSERT_TRUE(status.ok()) << status.ToString();
    constexpr float expected[] = {-3.0F, 8.0F, 1.0F, 2.0F, 3.0F, 0.0F, -10.0F, 5.0F, -1.0F, 0.0F, 4.0F, -2.0F};
    for (size_t i = 0; i < std::size(expected); ++i) {
        // Output batch axes are [2, 3]; each batch writes one row of two columns.
        const size_t batch = i / 2;
        const size_t offset = (batch / 3) * 12 + (batch % 3) * 4 + (i % 2);
        EXPECT_EQ(static_cast<float>(output[offset]), expected[i]) << i;
    }
    for (const size_t lane: std::array<size_t, 12>{2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23}) {
        EXPECT_EQ(static_cast<float>(output[lane]), padding) << lane;
    }
}

TYPED_TEST(CPUKernelMatMulA16Reference, AccumulatesInF32BeforeNarrowing) {
    const test::ScopedNearestGradualUnderflow fp_environment;
    ASSERT_TRUE(fp_environment.ok());
    const auto dtype = DataType::Make<TypeParam>();
    constexpr int64_t lhs_shape[] = {1, 3};
    constexpr int64_t lhs_strides[] = {3, 1};
    constexpr int64_t rhs_shape[] = {3, 2};
    constexpr int64_t rhs_strides[] = {2, 1};
    constexpr int64_t output_shape[] = {1, 2};
    const std::array<TypeParam, 3> lhs{4096.0F, 1.0F, -4096.0F};
    const std::array<TypeParam, 6> rhs{4096.0F, 1.0F, 1.0F, 1.0F, 4096.0F, 1.0F};
    std::array<TypeParam, 2> output{};
    const auto status = RunMatMul(TensorView{lhs.data(), dtype, lhs_shape, lhs_strides},
                                  TensorView{rhs.data(), dtype, rhs_shape, rhs_strides},
                                  MutableTensorView{output.data(), dtype, output_shape, rhs_strides});
    ASSERT_TRUE(status.ok()) << status.ToString();
    // FP32 loses the unit at 2^24 but preserves it at 4096.
    EXPECT_EQ(static_cast<float>(output[0]), 0.0F);
    EXPECT_EQ(static_cast<float>(output[1]), 1.0F);
}

TYPED_TEST(CPUKernelMatMulA16Reference, WritesPositiveZeroForZeroKAcrossBatches) {
    const auto dtype = DataType::Make<TypeParam>();
    constexpr int64_t lhs_shape[] = {3, 1, 0};
    constexpr int64_t rhs_shape[] = {1, 0, 1};
    constexpr int64_t output_shape[] = {3, 1, 1};
    constexpr int64_t input_strides[] = {std::numeric_limits<int64_t>::max(), 1, 1};
    constexpr int64_t output_strides[] = {2, 1, 1};
    std::array<uint16_t, 6> output{0x8000, 0xFFFF, 0x8000, 0xFFFF, 0x8000, 0xFFFF};
    const auto status = RunMatMul(TensorView{nullptr, dtype, lhs_shape, input_strides},
                                  TensorView{nullptr, dtype, rhs_shape, input_strides},
                                  MutableTensorView{output.data(), dtype, output_shape, output_strides});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_EQ(output, (std::array<uint16_t, 6>{0, 0xFFFF, 0, 0xFFFF, 0, 0xFFFF}));
}

TEST(CPUKernelMatMulA16, RejectsMixedInputDTypesAtBinding) {
    const auto fp16 = DataType::Float(16);
    const auto bf16 = DataType::BFloat(16);
    constexpr int64_t shape[] = {1, 1};
    constexpr int64_t strides[] = {1, 1};
    const Half lhs(2.0F);
    const BFloat16 rhs(3.0F);
    Half output(-1.0F);
    const auto status = RunMatMul(TensorView{&lhs, fp16, shape, strides},
                                  TensorView{&rhs, bf16, shape, strides},
                                  MutableTensorView{&output, fp16, shape, strides});
    EXPECT_EQ(status, StatusCode::kInvalidArgument) << status.ToString();
    EXPECT_EQ(static_cast<float>(output), -1.0F);
}

} // namespace
