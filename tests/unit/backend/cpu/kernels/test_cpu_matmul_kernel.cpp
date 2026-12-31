#include "aethermind/backend/cpu/cpu_backend.h"
#include "aethermind/backend/kernel_context.h"
#include "aethermind/backend/kernel_types.h"
#include "aethermind/execution/execution_bindings.h"
#include "aethermind/execution/execution_context.h"
#include "aethermind/execution/execution_plan_builder.h"
#include "aethermind/execution/executor.h"
#include "aethermind/operators/operator_inference.h"
#include "aethermind/runtime/runtime_builder.h"
#include "backend/cpu/kernels/matmul/matmul_internal.h"
#include "execution/test_execution_binding_helpers.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace {

using namespace aethermind;

KernelSelector MakeMatMulSelector() {
    return KernelSelector{
            .device_type = DeviceType::kCPU,
            .act_dtype = DataType::Float32(),
            .output_dtype = DataType::Float32(),
            .weight_dtype = DataType::Float32(),
            .weight_format = WeightFormat::kPlain,
            .phase = ExecPhase::kBoth,
    };
}

StatusOr<ResolvedKernel> PrepareMatMulKernel(bool transpose_rhs = false) {
    CpuBackend backend;
    return backend.PrepareKernel(
            OpType::kMatMul, MakeMatMulSelector(), OpParams{MatMulParams{.transpose_rhs = transpose_rhs}});
}

struct MatMulTestViews {
    TensorView lhs{};
    TensorView rhs{};
    MutableTensorView output{};
};

Status BuildMatMulPreparedParams(
        const ResolvedKernel& kernel,
        const MatMulTestViews& views,
        cpu::detail::MatMulPreparedArgs& prepared) noexcept {
    const std::array<TensorView, 2> inputs{views.lhs, views.rhs};
    const std::array<MutableTensorView, 1> outputs{views.output};
    return kernel.params_builder(
            KernelParamsBuildContext{
                    .inputs = inputs,
                    .outputs = outputs,
                    .attrs = kernel.attrs,
            },
            &prepared);
}

Status RunMatMulEntryWith(const ResolvedKernel& kernel,
                          const MatMulTestViews& views) noexcept {
    cpu::detail::MatMulPreparedArgs prepared;
    AM_RETURN_IF_ERROR(BuildMatMulPreparedParams(kernel, views, prepared));
    return kernel.fn(KernelContext{
            .kernel_params = &prepared,
            .attrs = kernel.attrs,
    });
}

Status RunMatMulEntry(const MatMulTestViews& views, bool transpose_rhs = false) noexcept {
    const auto kernel = PrepareMatMulKernel(transpose_rhs);
    if (!kernel.ok()) {
        return kernel.status();
    }
    return RunMatMulEntryWith(*kernel, views);
}

SymbolicShape StaticShape(std::initializer_list<int64_t> dims) {
    const std::vector<int64_t> shape(dims);
    return SymbolicShape(IntArrayView{shape});
}

TEST(CPUKernelMatMul, CpuBackendPreparesPlainF32Kernel) {
    const auto kernel = PrepareMatMulKernel(true);
    ASSERT_TRUE(kernel.ok()) << kernel.status().ToString();
    CpuBackend backend;
    bool vector = false;
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
    vector = backend.cpu_capabilities().effective_features.ContainsAll(
            CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}));
#endif
    EXPECT_EQ(kernel->op_type, OpType::kMatMul);
    EXPECT_EQ(std::string_view{kernel->name},
              vector ? "cpu::matmul_f32_avx2" : "cpu::matmul_f32_scalar");
    EXPECT_NE(kernel->fn, nullptr);
    EXPECT_NE(kernel->params_builder, nullptr);
    EXPECT_EQ(kernel->params_size, sizeof(cpu::detail::MatMulPreparedArgs));
    ASSERT_EQ(kernel->attrs.size(), 1U);
    EXPECT_EQ(std::to_integer<uint8_t>(kernel->attrs[0]), 1U);
}

using MatMulDriver = Status (*)(const cpu::detail::MatMulArgs&) noexcept;

void ExpectReferenceMatchForBroadcastBatches(MatMulDriver run, int64_t m, int64_t k, int64_t n) {
    const int64_t output_row_stride = n + 3;
    const int64_t lhs_shape[] = {2, 1, m, k};
    const int64_t lhs_strides[] = {m * (k + 2), m * (k + 2), k + 2, 1};
    const int64_t output_shape[] = {2, 3, m, n};
    const int64_t output_strides[] = {3 * m * output_row_stride, m * output_row_stride, output_row_stride, 1};
    const auto dtype = DataType::Float32();
    std::vector<float> lhs(2 * m * (k + 2));
    std::vector<float> rhs(3 * k * n);
    for (size_t i = 0; i < lhs.size(); ++i) {
        lhs[i] = static_cast<float>(static_cast<int>(i * 17 % 71) - 35) / 37.0F;
    }
    for (size_t i = 0; i < rhs.size(); ++i) {
        rhs[i] = static_cast<float>(static_cast<int>(i * 19 % 59) - 29) / 31.0F;
    }

    constexpr float padding = -100.0F;
    for (bool transpose_rhs: {false, true}) {
        SCOPED_TRACE(transpose_rhs);
        const int64_t rhs_shape[] = {3, transpose_rhs ? n : k, transpose_rhs ? k : n};
        const int64_t rhs_strides[] = {k * n, rhs_shape[2], 1};
        std::vector<float> actual(6 * m * output_row_stride, padding);
        std::vector<float> expected(actual.size(), padding);
        MatMulTestViews views{
                .lhs = TensorView{lhs.data(), dtype, lhs_shape, lhs_strides},
                .rhs = TensorView{rhs.data(), dtype, rhs_shape, rhs_strides},
                .output = MutableTensorView{expected.data(), dtype, output_shape, output_strides},
        };
        const auto kernel = PrepareMatMulKernel(transpose_rhs);
        ASSERT_TRUE(kernel.ok()) << kernel.status().ToString();
        ASSERT_EQ(kernel->params_size, sizeof(cpu::detail::MatMulPreparedArgs));
        cpu::detail::MatMulPreparedArgs prepared;
        const auto reference_binding = BuildMatMulPreparedParams(*kernel, views, prepared);
        ASSERT_TRUE(reference_binding.ok()) << reference_binding.ToString();
        const auto reference = cpu::detail::RunMatMulF32Ref(prepared.matmul_args);
        ASSERT_TRUE(reference.ok()) << reference.ToString();

        views.output = MutableTensorView{actual.data(), dtype, output_shape, output_strides};
        const auto binding = BuildMatMulPreparedParams(*kernel, views, prepared);
        ASSERT_TRUE(binding.ok()) << binding.ToString();
        const auto status = run(prepared.matmul_args);
        ASSERT_TRUE(status.ok()) << status.ToString();

        for (size_t i = 0; i < actual.size(); ++i) {
            if (i % output_row_stride < n) {
                EXPECT_NEAR(actual[i], expected[i], 1.0e-4F * std::max(1.0F, std::abs(expected[i]))) << i;
            } else {
                EXPECT_EQ(actual[i], padding) << i;
            }
        }
    }
}

void ExpectStridedReductionFallsBackToDoubleAccumulation(MatMulDriver run) {
    constexpr float max = std::numeric_limits<float>::max();
    constexpr float lhs[] = {max, 0.0F, max, 0.0F, 3.0F};
    constexpr float rhs[] = {2.0F, -2.0F, 1.0F};
    float output{};
    const cpu::detail::MatMulArgs args{
            .lhs = reinterpret_cast<const std::byte*>(lhs),
            .rhs = reinterpret_cast<const std::byte*>(rhs),
            .output = reinterpret_cast<std::byte*>(&output),
            .batch_count = 1,
            .m = 1,
            .n = 1,
            .k = 3,
            // One row, so the row stride is never addressed; the non-unit K
            // stride is what forces the double-accumulation fallback.
            .lhs_m_stride = 1,
            .lhs_k_stride = 2,
            .rhs_k_stride = 1,
            .rhs_n_stride = 1,
            .output_m_stride = 1,
            .output_n_stride = 1,
    };
    EXPECT_TRUE(run(args).ok());
    EXPECT_FLOAT_EQ(output, 3.0F);
}

Status RunScalarMatMul(const cpu::detail::MatMulArgs& args) noexcept {
    return cpu::detail::RunBatchMatMul<sizeof(float)>(args, &cpu::detail::RunGemmA32B32Scalar);
}

TEST(CPUKernelMatMulScalar, MatchesReferenceWithBroadcastBatchesAndPaddedRows) {
    ExpectReferenceMatchForBroadcastBatches(&RunScalarMatMul, 3, 129, 33);
}

TEST(CPUKernelMatMulScalar, StridedReductionFallsBackToDoubleAccumulation) {
    ExpectStridedReductionFallsBackToDoubleAccumulation(&RunScalarMatMul);
}

TEST(CPUKernelMatMulScalar, ExecutesGemmKernelFromPreparedArgs) {
    using namespace cpu::detail;
    constexpr int64_t lhs_shape[]{1, 3};
    constexpr int64_t lhs_strides[]{3, 1};
    constexpr int64_t rhs_shape[]{3, 1};
    constexpr int64_t output_shape[]{1, 1};
    constexpr int64_t unit_strides[]{1, 1};
    constexpr float lhs[] = {0x1p24F, 1.0F, -0x1p24F};
    constexpr float rhs[] = {1.0F, 1.0F, 1.0F};
    float output{};
    const auto dtype = DataType::Float32();
    const CpuBackend backend(CpuFeaturePolicy{.disabled_features = CpuFeatureSet::From({CpuFeature::kAvx2})});
    const auto kernel = backend.PrepareKernel(OpType::kMatMul, MakeMatMulSelector(), OpParams{MatMulParams{}});
    ASSERT_TRUE(kernel.ok()) << kernel.status().ToString();

    MatMulPreparedArgs prepared;
    const MatMulTestViews views{
            .lhs = TensorView{lhs, dtype, lhs_shape, lhs_strides},
            .rhs = TensorView{rhs, dtype, rhs_shape, unit_strides},
            .output = MutableTensorView{&output, dtype, output_shape, unit_strides},
    };
    const auto status = BuildMatMulPreparedParams(*kernel, views, prepared);
    ASSERT_TRUE(status.ok()) << status.ToString();
    ASSERT_EQ(prepared.kernel, &RunGemmA32B32Scalar);
    const KernelContext context{.kernel_params = &prepared, .attrs = kernel->attrs};
    EXPECT_TRUE(kernel->fn(context).ok());
    EXPECT_FLOAT_EQ(output, 0.0F);

    prepared.kernel = &RunGemmA32B32Ref;
    EXPECT_TRUE(kernel->fn(context).ok());
    EXPECT_FLOAT_EQ(output, 1.0F);
}

void ExpectZeroInnerDimensionWritesPositiveZeroAcrossBatches(MatMulDriver run) {
    std::array<float, 3> output{-1.0F, -1.0F, -1.0F};
    const cpu::detail::MatMulArgs args{
            .output = reinterpret_cast<std::byte*>(output.data()),
            .batch_count = 3,
            .m = 1,
            .n = 1,
            .output_m_stride = 1,
            .output_n_stride = 1,
            .batch_rank = 1,
            .batch_dims = {3},
            .lhs_batch_strides = {std::numeric_limits<int64_t>::max()},
            .rhs_batch_strides = {std::numeric_limits<int64_t>::max()},
            .output_batch_strides = {1},
    };
    EXPECT_TRUE(run(args).ok());
    for (float value: output) {
        EXPECT_EQ(value, 0.0F);
        EXPECT_FALSE(std::signbit(value));
    }
}

void ExpectEmptyBatchDoesNotAccessStorage(MatMulDriver run) {
    const cpu::detail::MatMulArgs args{
            .m = 2,
            .n = 3,
            .k = 4,
            .batch_rank = 1,
    };
    EXPECT_TRUE(run(args).ok());
}

TEST(CPUKernelMatMulScalar, ZeroInnerDimensionWritesPositiveZeroAcrossBatches) {
    ExpectZeroInnerDimensionWritesPositiveZeroAcrossBatches(&RunScalarMatMul);
}

TEST(CPUKernelMatMulScalar, EmptyBatchDoesNotAccessStorage) {
    ExpectEmptyBatchDoesNotAccessStorage(&RunScalarMatMul);
}

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
class CPUKernelMatMulAvx2 : public testing::Test {
protected:
    void SetUp() override {
        const CpuBackend backend;
        const auto required = CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma});
        if (!backend.cpu_capabilities().effective_features.ContainsAll(required)) {
            GTEST_SKIP() << "AVX2 and FMA are required for this kernel";
        }
    }
};

Status RunAvx2MatMul(const cpu::detail::MatMulArgs& args) noexcept {
    return cpu::detail::RunBatchMatMul<sizeof(float)>(args, cpu::detail::SelectMatMulA32B32Avx2Kernel(args));
}

TEST_F(CPUKernelMatMulAvx2, BindsGemmKernelForRhsLayout) {
    using namespace cpu::detail;
    constexpr int64_t m = 4;
    constexpr int64_t k = 8;
    constexpr int64_t lhs_shape[]{m, k};
    constexpr int64_t lhs_strides[]{k, 1};
    const std::array<float, m * k> lhs{};
    const std::array<float, k * 8> rhs{};
    std::array<float, m * 8> output{};
    const auto dtype = DataType::Float32();

    struct Case {
        bool transpose_rhs;
        int64_t n;
        GemmKernel expected;
    };
    for (const auto& [transpose_rhs, n, expected]: {Case{true, 8, &RunGemmA32B32RhsKContigAvx2},
                                                    Case{false, 8, &RunGemmA32B32RhsNContigAvx2},
                                                    Case{false, 7, &RunGemmA32B32Scalar}}) {
        SCOPED_TRACE(testing::Message() << "transpose_rhs=" << transpose_rhs << ", n=" << n);
        const int64_t rhs_shape[]{transpose_rhs ? n : k, transpose_rhs ? k : n};
        const int64_t rhs_strides[]{rhs_shape[1], 1};
        const int64_t output_shape[]{m, n};
        const int64_t output_strides[]{n, 1};
        const auto kernel = PrepareMatMulKernel(transpose_rhs);
        ASSERT_TRUE(kernel.ok()) << kernel.status().ToString();
        ASSERT_EQ(kernel->params_size, sizeof(MatMulPreparedArgs));
        MatMulPreparedArgs prepared;
        const auto status = BuildMatMulPreparedParams(*kernel,
                                                      {TensorView{lhs.data(), dtype, lhs_shape, lhs_strides},
                                                       TensorView{rhs.data(), dtype, rhs_shape, rhs_strides},
                                                       MutableTensorView{output.data(), dtype, output_shape, output_strides}},
                                                      prepared);
        EXPECT_TRUE(status.ok()) << status.ToString();
        EXPECT_EQ(prepared.kernel, expected);
    }
}

TEST_F(CPUKernelMatMulAvx2, MatchesReferenceWithBroadcastBatchesAndPaddedRows) {
    ExpectReferenceMatchForBroadcastBatches(&RunAvx2MatMul, 11, 129, 65);
}

TEST_F(CPUKernelMatMulAvx2, UsesFmaAtNContigShapesBelowFormerGate) {
    constexpr int64_t m = 4;
    constexpr int64_t k = 128;
    constexpr int64_t n = 64;
    constexpr float delta = 0x1p-23F;
    std::array<float, m * k> lhs{};
    std::array<float, k * n> rhs{};
    std::array<float, m * n> output{};
    lhs[0] = 1.0F;
    lhs[1] = 1.0F + delta;
    rhs[0] = -1.0F;
    rhs[n] = 1.0F - delta;
    cpu::detail::MatMulArgs args{
            .lhs = reinterpret_cast<const std::byte*>(lhs.data()),
            .rhs = reinterpret_cast<const std::byte*>(rhs.data()),
            .output = reinterpret_cast<std::byte*>(output.data()),
            .batch_count = 1,
            .m = m,
            .n = n,
            .k = k,
            .lhs_m_stride = k,
            .lhs_k_stride = 1,
            .rhs_k_stride = n,
            .rhs_n_stride = 1,
            .output_m_stride = n,
            .output_n_stride = 1,
    };

    ASSERT_TRUE(RunAvx2MatMul(args).ok());
    EXPECT_EQ(output.front(), -0x1p-46F);

    args.k = k - 1;
    ASSERT_TRUE(RunAvx2MatMul(args).ok());
    EXPECT_EQ(output.front(), -0x1p-46F);
}

TEST_F(CPUKernelMatMulAvx2, UsesMaskedFmaForTallNarrowRhs) {
    constexpr int64_t m = 128;
    constexpr int64_t k = 8;
    constexpr int64_t n = 5;
    constexpr float delta = 0x1p-23F;
    constexpr int64_t lhs_shape[]{m, k};
    constexpr int64_t lhs_strides[]{k, 1};
    constexpr int64_t rhs_shape[]{k, n};
    constexpr int64_t output_shape[]{m, n};
    constexpr int64_t row_strides[]{n, 1};
    std::array<float, m * k> lhs{};
    std::array<float, k * n> rhs{};
    std::array<float, m * n> output{};
    lhs[0] = 1.0F;
    lhs[2] = 1.0F + delta;
    rhs[0] = -1.0F;
    rhs[2 * n] = 1.0F - delta;

    const auto dtype = DataType::Float32();
    const Status status = RunMatMulEntry({
            .lhs = TensorView{lhs.data(), dtype, lhs_shape, lhs_strides},
            .rhs = TensorView{rhs.data(), dtype, rhs_shape, row_strides},
            .output = MutableTensorView{output.data(), dtype, output_shape, row_strides},
    });
    EXPECT_TRUE(status.ok()) << status.ToString();
    EXPECT_EQ(output.front(), -0x1p-46F);
}

TEST_F(CPUKernelMatMulAvx2, StridedReductionFallsBackToDoubleAccumulation) {
    ExpectStridedReductionFallsBackToDoubleAccumulation(&RunAvx2MatMul);
}

TEST_F(CPUKernelMatMulAvx2, ZeroInnerDimensionWritesPositiveZeroAcrossBatches) {
    ExpectZeroInnerDimensionWritesPositiveZeroAcrossBatches(&RunAvx2MatMul);
}

TEST_F(CPUKernelMatMulAvx2, EmptyBatchDoesNotAccessStorage) {
    ExpectEmptyBatchDoesNotAccessStorage(&RunAvx2MatMul);
}
#endif

TEST(CPUKernelMatMul, ReferenceExecutesRankTwoMatrices) {
    constexpr int64_t lhs_shape[2] = {2, 3};
    constexpr int64_t lhs_strides[2] = {3, 1};
    constexpr int64_t rhs_shape[2] = {3, 2};
    constexpr int64_t rhs_strides[2] = {2, 1};
    constexpr int64_t output_shape[2] = {2, 2};
    constexpr int64_t output_strides[2] = {2, 1};
    constexpr float lhs[6] = {1.0F, 2.0F, 3.0F, -1.0F, 0.0F, 4.0F};
    constexpr float rhs[6] = {2.0F, -1.0F, 0.5F, 3.0F, -2.0F, 1.0F};
    float output[4] = {};

    const Status status = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{lhs, DataType::Float32(), lhs_shape, lhs_strides},
            .rhs = TensorView{rhs, DataType::Float32(), rhs_shape, rhs_strides},
            .output = MutableTensorView{output, DataType::Float32(), output_shape, output_strides},
    });

    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_FLOAT_EQ(output[0], -3.0F);
    EXPECT_FLOAT_EQ(output[1], 8.0F);
    EXPECT_FLOAT_EQ(output[2], -10.0F);
    EXPECT_FLOAT_EQ(output[3], 5.0F);
}

TEST(CPUKernelMatMul, ReferenceNormalizesTransposeAndStridedLayouts) {
    // A has padded rows, the transposed RHS carries its own padded pitch, and
    // the output is column-major: one unit stride per operand, three different
    // leading dimensions.
    constexpr int64_t lhs_shape[2] = {2, 3};
    constexpr int64_t lhs_strides[2] = {7, 1};
    constexpr int64_t rhs_shape[2] = {2, 3};
    constexpr int64_t rhs_strides[2] = {5, 1};
    constexpr int64_t output_shape[2] = {2, 2};
    constexpr int64_t output_strides[2] = {1, 8};
    std::array<float, 12> lhs{};
    std::array<float, 9> rhs{};
    std::array<float, 12> output{};
    lhs[0] = 1.0F;
    lhs[1] = 2.0F;
    lhs[2] = 3.0F;
    lhs[7] = -1.0F;
    lhs[8] = 0.0F;
    lhs[9] = 4.0F;
    rhs[0] = 2.0F;
    rhs[1] = 0.5F;
    rhs[2] = -2.0F;
    rhs[5] = -1.0F;
    rhs[6] = 3.0F;
    rhs[7] = 1.0F;

    const Status status = RunMatMulEntry(
            MatMulTestViews{
                    .lhs = TensorView{lhs.data(), DataType::Float32(), lhs_shape, lhs_strides},
                    .rhs = TensorView{rhs.data(), DataType::Float32(), rhs_shape, rhs_strides},
                    .output = MutableTensorView{output.data(), DataType::Float32(), output_shape,
                                                output_strides},
            },
            true);

    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_FLOAT_EQ(output[0], -3.0F);
    EXPECT_FLOAT_EQ(output[8], 8.0F);
    EXPECT_FLOAT_EQ(output[1], -10.0F);
    EXPECT_FLOAT_EQ(output[9], 5.0F);
}

TEST(CPUKernelMatMul, ReferenceBroadcastsDifferentRankBatchDimensions) {
    constexpr int64_t lhs_shape[4] = {2, 1, 1, 2};
    constexpr int64_t lhs_strides[4] = {2, 2, 2, 1};
    constexpr int64_t rhs_shape[3] = {3, 2, 2};
    constexpr int64_t rhs_strides[3] = {4, 2, 1};
    constexpr int64_t output_shape[4] = {2, 3, 1, 2};
    constexpr int64_t output_strides[4] = {6, 2, 2, 1};
    constexpr float lhs[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    constexpr float rhs[12] = {
            1.0F,
            1.0F,
            2.0F,
            2.0F,
            2.0F,
            1.0F,
            2.0F,
            3.0F,
            3.0F,
            1.0F,
            2.0F,
            4.0F,
    };
    float output[12] = {};

    const Status status = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{lhs, DataType::Float32(), lhs_shape, lhs_strides},
            .rhs = TensorView{rhs, DataType::Float32(), rhs_shape, rhs_strides},
            .output = MutableTensorView{output, DataType::Float32(), output_shape, output_strides},
    });

    ASSERT_TRUE(status.ok()) << status.ToString();
    constexpr float expected[12] = {5.0F, 5.0F, 6.0F, 7.0F, 7.0F, 9.0F,
                                    11.0F, 11.0F, 14.0F, 15.0F, 17.0F, 19.0F};
    for (size_t i = 0; i < std::size(expected); ++i) {
        EXPECT_FLOAT_EQ(output[i], expected[i]) << "output index " << i;
    }
}

TEST(CPUKernelMatMul, ReferenceAllowsRepeatedInputElements) {
    constexpr int64_t lhs_shape[2] = {2, 2};
    constexpr int64_t lhs_strides[2] = {0, 1};
    constexpr int64_t rhs_shape[2] = {2, 2};
    constexpr int64_t rhs_strides[2] = {2, 1};
    constexpr int64_t output_shape[2] = {2, 2};
    constexpr int64_t output_strides[2] = {2, 1};
    constexpr float lhs[2] = {2.0F, -3.0F};
    constexpr float rhs[4] = {1.0F, 0.0F, 0.0F, 1.0F};
    float output[4] = {};

    const Status status = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{lhs, DataType::Float32(), lhs_shape, lhs_strides},
            .rhs = TensorView{rhs, DataType::Float32(), rhs_shape, rhs_strides},
            .output = MutableTensorView{output, DataType::Float32(), output_shape, output_strides},
    });

    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_FLOAT_EQ(output[0], 2.0F);
    EXPECT_FLOAT_EQ(output[1], -3.0F);
    EXPECT_FLOAT_EQ(output[2], 2.0F);
    EXPECT_FLOAT_EQ(output[3], -3.0F);
}

TEST(CPUKernelMatMul, ZeroInnerDimensionWritesZeroWithoutInputStorage) {
    constexpr int64_t lhs_shape[2] = {2, 0};
    constexpr int64_t lhs_strides[2] = {1, 1};
    constexpr int64_t rhs_shape[2] = {0, 3};
    constexpr int64_t rhs_strides[2] = {3, 1};
    constexpr int64_t output_shape[2] = {2, 3};
    constexpr int64_t output_strides[2] = {3, 1};
    float output[6] = {1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F};

    const Status status = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{nullptr, DataType::Float32(), lhs_shape, lhs_strides},
            .rhs = TensorView{nullptr, DataType::Float32(), rhs_shape, rhs_strides},
            .output = MutableTensorView{output, DataType::Float32(), output_shape, output_strides},
    });

    ASSERT_TRUE(status.ok()) << status.ToString();
    for (float value: output) {
        EXPECT_FLOAT_EQ(value, 0.0F);
    }
}

TEST(CPUKernelMatMul, EmptyMatrixAndBatchDimensionsAreSuccessfulNoOps) {
    constexpr int64_t lhs_empty_m_shape[2] = {0, 3};
    constexpr int64_t lhs_empty_m_strides[2] = {3, 1};
    constexpr int64_t rhs_shape[2] = {3, 2};
    constexpr int64_t rhs_strides[2] = {2, 1};
    constexpr int64_t output_empty_m_shape[2] = {0, 2};
    constexpr int64_t output_empty_m_strides[2] = {2, 1};
    constexpr float rhs[6] = {};
    EXPECT_TRUE(RunMatMulEntry(MatMulTestViews{
                                       .lhs = TensorView{nullptr, DataType::Float32(), lhs_empty_m_shape,
                                                         lhs_empty_m_strides},
                                       .rhs = TensorView{rhs, DataType::Float32(), rhs_shape, rhs_strides},
                                       .output = MutableTensorView{nullptr, DataType::Float32(),
                                                                   output_empty_m_shape,
                                                                   output_empty_m_strides},
                               })
                        .ok());

    constexpr int64_t rhs_empty_n_shape[2] = {3, 0};
    constexpr int64_t rhs_empty_n_strides[2] = {1, 1};
    constexpr int64_t lhs_non_empty_shape[2] = {2, 3};
    constexpr int64_t lhs_non_empty_strides[2] = {3, 1};
    constexpr int64_t output_empty_n_shape[2] = {2, 0};
    constexpr int64_t output_empty_n_strides[2] = {1, 1};
    constexpr float lhs_non_empty[6] = {};
    EXPECT_TRUE(RunMatMulEntry(MatMulTestViews{
                                       .lhs = TensorView{lhs_non_empty, DataType::Float32(), lhs_non_empty_shape,
                                                         lhs_non_empty_strides},
                                       .rhs = TensorView{nullptr, DataType::Float32(), rhs_empty_n_shape,
                                                         rhs_empty_n_strides},
                                       .output = MutableTensorView{nullptr, DataType::Float32(),
                                                                   output_empty_n_shape,
                                                                   output_empty_n_strides},
                               })
                        .ok());

    constexpr int64_t lhs_empty_batch_shape[3] = {0, 2, 3};
    constexpr int64_t lhs_empty_batch_strides[3] = {6, 3, 1};
    constexpr int64_t rhs_batched_shape[3] = {1, 3, 2};
    constexpr int64_t rhs_batched_strides[3] = {6, 2, 1};
    constexpr int64_t output_empty_batch_shape[3] = {0, 2, 2};
    constexpr int64_t output_empty_batch_strides[3] = {4, 2, 1};
    constexpr float rhs_batched[6] = {};
    EXPECT_TRUE(RunMatMulEntry(MatMulTestViews{
                                       .lhs = TensorView{nullptr, DataType::Float32(), lhs_empty_batch_shape,
                                                         lhs_empty_batch_strides},
                                       .rhs = TensorView{rhs_batched, DataType::Float32(), rhs_batched_shape,
                                                         rhs_batched_strides},
                                       .output = MutableTensorView{nullptr, DataType::Float32(),
                                                                   output_empty_batch_shape,
                                                                   output_empty_batch_strides},
                               })
                        .ok());
}

TEST(CPUKernelMatMulEntry, RejectsIncorrectOutputShape) {
    constexpr int64_t lhs_shape[2] = {2, 2};
    constexpr int64_t lhs_strides[2] = {2, 1};
    constexpr int64_t rhs_shape[2] = {2, 2};
    constexpr int64_t rhs_strides[2] = {2, 1};
    constexpr int64_t output_strides[2] = {2, 1};
    constexpr int64_t incorrect_output_shape[2] = {2, 3};
    float lhs[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    constexpr float rhs[4] = {1.0F, 0.0F, 0.0F, 1.0F};
    float output[6] = {};

    const Status wrong_shape = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{lhs, DataType::Float32(), lhs_shape, lhs_strides},
            .rhs = TensorView{rhs, DataType::Float32(), rhs_shape, rhs_strides},
            .output = MutableTensorView{output, DataType::Float32(), incorrect_output_shape, output_strides},
    });
    EXPECT_EQ(wrong_shape, StatusCode::kInvalidArgument) << wrong_shape.ToString();
}

TEST(CPUKernelMatMulEntry, RejectsOverlappingOutputLayout) {
    constexpr int64_t matrix_shape[2] = {2, 2};
    constexpr int64_t matrix_strides[2] = {2, 1};
    constexpr int64_t overlapping_output_strides[2] = {1, 1};
    constexpr float lhs[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    constexpr float rhs[4] = {1.0F, 0.0F, 0.0F, 1.0F};
    float output[4] = {};

    const Status overlapping_output = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{lhs, DataType::Float32(), matrix_shape, matrix_strides},
            .rhs = TensorView{rhs, DataType::Float32(), matrix_shape, matrix_strides},
            .output = MutableTensorView{output, DataType::Float32(), matrix_shape,
                                        overlapping_output_strides},
    });
    EXPECT_EQ(overlapping_output, StatusCode::kInvalidArgument)
            << overlapping_output.ToString();
}

TEST(CPUKernelMatMulEntry, RejectsPartiallyAliasedLhsOutput) {
    constexpr int64_t matrix_shape[2] = {2, 2};
    constexpr int64_t matrix_strides[2] = {2, 1};
    float lhs[5] = {1.0F, 2.0F, 3.0F, 4.0F, 0.0F};
    constexpr float rhs[4] = {1.0F, 0.0F, 0.0F, 1.0F};

    const Status partial_alias = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{lhs, DataType::Float32(), matrix_shape, matrix_strides},
            .rhs = TensorView{rhs, DataType::Float32(), matrix_shape, matrix_strides},
            .output = MutableTensorView{lhs + 1, DataType::Float32(), matrix_shape, matrix_strides},
    });
    EXPECT_EQ(partial_alias, StatusCode::kInvalidArgument) << partial_alias.ToString();
}

TEST(CPUKernelMatMulEntry, RejectsPartiallyAliasedRhsOutput) {
    constexpr int64_t matrix_shape[2] = {2, 2};
    constexpr int64_t matrix_strides[2] = {2, 1};
    constexpr float lhs[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    float rhs[5] = {1.0F, 0.0F, 0.0F, 1.0F, 0.0F};

    const Status partial_alias = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{lhs, DataType::Float32(), matrix_shape, matrix_strides},
            .rhs = TensorView{rhs, DataType::Float32(), matrix_shape, matrix_strides},
            .output = MutableTensorView{rhs + 1, DataType::Float32(), matrix_shape, matrix_strides},
    });
    EXPECT_EQ(partial_alias, StatusCode::kInvalidArgument) << partial_alias.ToString();
}

TEST(CPUKernelMatMulEntry, RejectsOverflowBeforeAddressCalculation) {
    constexpr int64_t lhs_shape[2] = {2, 2};
    constexpr int64_t lhs_strides[2] = {std::numeric_limits<int64_t>::max(), 1};
    constexpr int64_t rhs_shape[2] = {2, 2};
    constexpr int64_t rhs_strides[2] = {2, 1};
    constexpr int64_t output_shape[2] = {2, 2};
    constexpr int64_t output_strides[2] = {2, 1};
    constexpr float storage[4] = {};
    float output[4] = {};

    const Status status = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{storage, DataType::Float32(), lhs_shape, lhs_strides},
            .rhs = TensorView{storage, DataType::Float32(), rhs_shape, rhs_strides},
            .output = MutableTensorView{output, DataType::Float32(), output_shape, output_strides},
    });
    EXPECT_EQ(status, StatusCode::kInvalidArgument) << status.ToString();
}

TEST(CPUKernelMatMulEntry, RejectsInvalidDtype) {
    constexpr int64_t matrix_shape[2] = {2, 2};
    constexpr int64_t matrix_strides[2] = {2, 1};
    float storage[8] = {};

    const Status bad_dtype = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{storage, DataType::Double(), matrix_shape, matrix_strides},
            .rhs = TensorView{storage, DataType::Float32(), matrix_shape, matrix_strides},
            .output = MutableTensorView{storage + 4, DataType::Float32(), matrix_shape, matrix_strides},
    });
    EXPECT_EQ(bad_dtype, StatusCode::kInvalidArgument) << bad_dtype.ToString();
}

TEST(CPUKernelMatMulEntry, RejectsRankOneInput) {
    constexpr int64_t matrix_shape[2] = {2, 2};
    constexpr int64_t matrix_strides[2] = {2, 1};
    constexpr int64_t rank_one_shape[1] = {2};
    constexpr int64_t rank_one_strides[1] = {1};
    float storage[8] = {};

    const Status bad_rank = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{storage, DataType::Float32(), rank_one_shape, rank_one_strides},
            .rhs = TensorView{storage, DataType::Float32(), matrix_shape, matrix_strides},
            .output = MutableTensorView{storage + 4, DataType::Float32(), matrix_shape, matrix_strides},
    });
    EXPECT_EQ(bad_rank, StatusCode::kInvalidArgument) << bad_rank.ToString();
}

TEST(CPUKernelMatMulEntry, RejectsMismatchedInnerDimension) {
    constexpr int64_t matrix_shape[2] = {2, 2};
    constexpr int64_t matrix_strides[2] = {2, 1};
    constexpr int64_t bad_rhs_shape[2] = {3, 2};
    float storage[12] = {};

    const Status bad_inner_dimension = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{storage, DataType::Float32(), matrix_shape, matrix_strides},
            .rhs = TensorView{storage, DataType::Float32(), bad_rhs_shape, matrix_strides},
            .output = MutableTensorView{storage + 6, DataType::Float32(), matrix_shape, matrix_strides},
    });
    EXPECT_EQ(bad_inner_dimension, StatusCode::kInvalidArgument)
            << bad_inner_dimension.ToString();
}

TEST(CPUKernelMatMulEntry, RejectsIncompatibleBatchDimensions) {
    constexpr int64_t lhs_batch_shape[3] = {2, 2, 2};
    constexpr int64_t rhs_batch_shape[3] = {3, 2, 2};
    constexpr int64_t batch_strides[3] = {4, 2, 1};
    constexpr int64_t output_batch_shape[3] = {3, 2, 2};
    float storage[12] = {};

    const Status bad_batch_shape = RunMatMulEntry(MatMulTestViews{
            .lhs = TensorView{storage, DataType::Float32(), lhs_batch_shape, batch_strides},
            .rhs = TensorView{storage, DataType::Float32(), rhs_batch_shape, batch_strides},
            .output = MutableTensorView{storage, DataType::Float32(), output_batch_shape, batch_strides},
    });
    EXPECT_EQ(bad_batch_shape, StatusCode::kInvalidArgument) << bad_batch_shape.ToString();
}

TEST(CPUKernelMatMulEntry, RejectsCorruptTransposeMetadata) {
    auto kernel = PrepareMatMulKernel();
    ASSERT_TRUE(kernel.ok()) << kernel.status().ToString();
    ASSERT_EQ(kernel->attrs.size(), 1U);
    kernel->attrs[0] = static_cast<std::byte>(2);

    constexpr int64_t matrix_shape[2] = {2, 2};
    constexpr int64_t matrix_strides[2] = {2, 1};
    constexpr float lhs[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    constexpr float rhs[4] = {1.0F, 0.0F, 0.0F, 1.0F};
    float output[4] = {};

    cpu::detail::MatMulPreparedArgs prepared;
    const auto status = BuildMatMulPreparedParams(
            *kernel,
            MatMulTestViews{
                    .lhs = TensorView{lhs, DataType::Float32(), matrix_shape, matrix_strides},
                    .rhs = TensorView{rhs, DataType::Float32(), matrix_shape, matrix_strides},
                    .output = MutableTensorView{output, DataType::Float32(), matrix_shape, matrix_strides},
            },
            prepared);
    EXPECT_EQ(status, StatusCode::kInvalidArgument) << status.ToString();
}

TEST(CPUKernelMatMul, ExecutionPlanBuilderRunsResolvedKernel) {
    RuntimeBuilder builder;
    Runtime runtime = builder.Build();
    const std::vector<TensorSpec> inputs = {
            TensorSpec{.dtype = DataType::Float32(), .shape = StaticShape({2, 3})},
            TensorSpec{.dtype = DataType::Float32(), .shape = StaticShape({3, 2})},
    };
    const auto analyzed = InferOperator(OpType::kMatMul, OpParams{MatMulParams{}}, inputs);
    ASSERT_TRUE(analyzed.ok()) << analyzed.status().ToString();

    const std::vector<ExecutionPlanNodeSpec> nodes = {
            ExecutionPlanNodeSpec{
                    .op_type = OpType::kMatMul,
                    .selector = MakeMatMulSelector(),
                    .input_specs = inputs,
                    .output_specs = analyzed->outputs,
                    .runtime_checks = analyzed->runtime_checks,
                    .op_params = OpParams{MatMulParams{}},
            },
    };
    const auto plan = ExecutionPlanBuilder::Build(runtime, nodes);
    ASSERT_TRUE(plan.ok()) << plan.status().ToString();

    constexpr int64_t lhs_shape[2] = {2, 3};
    constexpr int64_t lhs_strides[2] = {3, 1};
    constexpr int64_t rhs_shape[2] = {3, 2};
    constexpr int64_t rhs_strides[2] = {2, 1};
    constexpr int64_t output_shape[2] = {2, 2};
    constexpr int64_t output_strides[2] = {2, 1};
    constexpr float lhs[6] = {1.0F, 2.0F, 3.0F, -1.0F, 0.0F, 4.0F};
    constexpr float rhs[6] = {2.0F, -1.0F, 0.5F, 3.0F, -2.0F, 1.0F};
    float output[4] = {};

    test::ExecutionBindingCollector collector(*plan, runtime.GetAllocator(Device::CPU()));
    collector.Set(0, StepTensorBinding{
                             .inputs = {
                                     TensorView{lhs, DataType::Float32(), lhs_shape, lhs_strides},
                                     TensorView{rhs, DataType::Float32(), rhs_shape, rhs_strides},
                             },
                             .outputs = {
                                     MutableTensorView{output, DataType::Float32(), output_shape, output_strides},
                             },
                     });
    auto bindings = collector.CreateContext();
    ASSERT_TRUE(bindings.ok()) << bindings.status().ToString();
    ASSERT_TRUE(Executor::Execute(*plan, *bindings).ok());
    EXPECT_FLOAT_EQ(output[0], -3.0F);
    EXPECT_FLOAT_EQ(output[1], 8.0F);
    EXPECT_FLOAT_EQ(output[2], -10.0F);
    EXPECT_FLOAT_EQ(output[3], 5.0F);
}

} // namespace
