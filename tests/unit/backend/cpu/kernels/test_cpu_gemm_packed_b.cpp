#include "aethermind/backend/cpu/cpu_backend.h"
#include "aethermind/backend/cpu/cpu_info.h"
#include "aethermind/backend/cpu/cpu_packed_weight_layout.h"
#include "aethermind/backend/kernel_context.h"
#include "aethermind/base/macros.h"
#include "backend/cpu/cpu_backend_internal.h"
#include "backend/cpu/kernels/gemm/gemm_internal.h"
#include "test_utils/test_allocator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <string_view>
#include <vector>

namespace {

using namespace aethermind;

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)

bool CanExecutePackedAvx2() {
    const auto capabilities = cpu::DetectCpuCapabilities();
    return capabilities.ok() &&
           capabilities->effective_features.Contains(CpuFeature::kAvx2) &&
           capabilities->effective_features.Contains(CpuFeature::kFma);
}

float TestValue(size_t index) {
    return static_cast<float>(static_cast<int64_t>((index * 13U + 7U) % 31U) - 15) *
           0.0625F;
}

void Fill(std::vector<float>& values) {
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = TestValue(i);
    }
}

std::unique_ptr<PackedWeight> PackBpanel(int64_t n,
                                         int64_t k,
                                         std::vector<float>& weights,
                                         const KernelSelector& selector) {
    const int64_t shape[] = {n, k};
    const int64_t strides[] = {k, 1};
    const TensorView weight_view(
            weights.data(), DataType::Float32(), shape, strides);
    const std::array<TensorView, 1> components{weight_view};
    auto packed = cpu::internal::PackWeightsWithRecipe(
            OpType::kLinear, components, selector,
            cpu::CpuBPanelF32Kc512Nr16Recipe(), test::TestCpuAllocator());
    if (!packed.ok()) {
        ADD_FAILURE() << packed.status().ToString();
        return nullptr;
    }
    return std::move(*packed);
}

using PackedGemmDriver = Status (*)(const cpu::detail::PackedGemmF32Args&) noexcept;

void ExpectPackedDriverMatchesReference(int64_t m,
                                        int64_t n,
                                        int64_t k,
                                        int64_t logical_n,
                                        int64_t weight_n_offset,
                                        PackedGemmDriver driver) {
    const int64_t output_n = n;
    const int64_t output_stride = output_n + 3;
    std::vector<float> lhs(static_cast<size_t>(m * k));
    std::vector<float> weights(static_cast<size_t>(logical_n * k));
    std::vector<float> packed_output(static_cast<size_t>(m * output_stride), -7.0F);
    std::vector<float> reference_output(static_cast<size_t>(m * output_stride), 13.0F);
    Fill(lhs);
    Fill(weights);

    KernelSelector selector{
            .device_type = DeviceType::kCPU,
            .act_dtype = DataType::Float32(),
            .output_dtype = DataType::Float32(),
            .weight_dtype = DataType::Float32(),
            .weight_format = WeightFormat::kPacked,
            .phase = ExecPhase::kBoth,
    };
    auto artifact = PackBpanel(logical_n, k, weights, selector);
    ASSERT_NE(artifact, nullptr);
    const auto* const packed_data = static_cast<const float*>(artifact->storage().data());
    const int64_t n_blocks = logical_n / cpu::kCpuBPanelF32Kc512Nr16NR +
                             (logical_n % cpu::kCpuBPanelF32Kc512Nr16NR != 0);
    const cpu::detail::PackedGemmF32Args packed_args{
            .gemm = cpu::detail::GemmArgs{
                    .a = reinterpret_cast<const std::byte*>(lhs.data()),
                    .b = nullptr,
                    .c = reinterpret_cast<std::byte*>(packed_output.data()),
                    .m = m,
                    .n = output_n,
                    .k = k,
                    .a_m_stride = k,
                    .a_k_stride = 1,
                    .b_k_stride = 0,
                    .b_n_stride = 0,
                    .c_m_stride = output_stride,
                    .c_n_stride = 1,
            },
            .packed_b = reinterpret_cast<const std::byte*>(packed_data),
            .packed_nbytes = artifact->storage().nbytes(),
            .logical_n = logical_n,
            .logical_k = k,
            .weight_n_offset = weight_n_offset,
            .n_blocks = n_blocks,
    };
    const cpu::detail::GemmArgs reference_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(weights.data() + weight_n_offset * k),
            .c = reinterpret_cast<std::byte*>(reference_output.data()),
            .m = m,
            .n = output_n,
            .k = k,
            .a_m_stride = k,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = k,
            .c_m_stride = output_stride,
            .c_n_stride = 1,
    };

    const Status packed_status = driver(packed_args);
    ASSERT_TRUE(packed_status.ok()) << packed_status.ToString();
    cpu::detail::RunGemmA32B32Reference(reference_args);
    const float absolute_tolerance =
            2.0e-4F + 2.0e-5F * std::sqrt(static_cast<float>(k));
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = 0; col < output_n; ++col) {
            const size_t index = static_cast<size_t>(row * output_stride + col);
            const float absolute_error = std::fabs(packed_output[index] -
                                                   reference_output[index]);
            const float relative_error = absolute_error /
                                         std::max(std::fabs(reference_output[index]), 1.0e-6F);
            EXPECT_TRUE(absolute_error <= absolute_tolerance || relative_error <= 2.0e-4F)
                    << "row=" << row << " col=" << col
                    << " actual=" << packed_output[index]
                    << " expected=" << reference_output[index];
        }
        for (int64_t col = output_n; col < output_stride; ++col) {
            EXPECT_EQ(packed_output[static_cast<size_t>(row * output_stride + col)],
                      -7.0F)
                    << "output guard row=" << row << " col=" << col;
        }
    }
}

TEST(CpuGemmPackedB, ScanSupportsUnalignedOutputSliceKPanelsAndNtail) {
    if (!CanExecutePackedAvx2()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }
    ExpectPackedDriverMatchesReference(1, 30, 513, 37, 3, &cpu::detail::RunGemmA32B32PackedBScan);
}

TEST(CpuGemmPackedB, ReferenceEntryMatchesUnpackedReference) {
    ExpectPackedDriverMatchesReference(9, 16, 513, 32, 16, &cpu::detail::RunGemmA32B32PackedBReference);
}

TEST(CpuGemmPackedB, BlockedHandlesMAndNTailsWithoutOverwritingEdges) {
    if (!CanExecutePackedAvx2()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }
    ExpectPackedDriverMatchesReference(11, 19, 33, 35, 16, &cpu::detail::RunGemmA32B32PackedB);
}

TEST(CpuGemmPackedB, SelectsScanWhenLargeMHasNoFullColumnTile) {
    if (!CanExecutePackedAvx2()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }
    ExpectPackedDriverMatchesReference(9, 15, 513, 31, 16, &cpu::detail::RunGemmA32B32PackedB);
}

TEST(CpuGemmPackedB, ZeroKWritesPositiveZeroToStridedOutput) {
    if (!CanExecutePackedAvx2()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }
    constexpr int64_t m = 9;
    constexpr int64_t n = 3;
    constexpr int64_t output_stride = n * 2 + 1;
    std::array<float, m * output_stride> output;
    output.fill(-7.0F);
    // Row-major output with padded rows: one unit stride, so the contract can
    // express it. Padded columns must stay untouched by the zero-K write.
    const cpu::detail::PackedGemmF32Args packed{
            .gemm = cpu::detail::GemmArgs{
                    .a = nullptr,
                    .b = nullptr,
                    .c = reinterpret_cast<std::byte*>(output.data()),
                    .m = m,
                    .n = n,
                    .k = 0,
                    .a_m_stride = 0,
                    .a_k_stride = 0,
                    .b_k_stride = 0,
                    .b_n_stride = 0,
                    .c_m_stride = output_stride,
                    .c_n_stride = 1,
            },
            .logical_n = n,
            .n_blocks = 1,
    };
    const Status status = cpu::detail::RunGemmA32B32PackedB(packed);
    ASSERT_TRUE(status.ok()) << status.ToString();
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = 0; col < output_stride; ++col) {
            const float value = output[row * output_stride + col];
            if (col < n) {
                EXPECT_EQ(value, 0.0F);
                EXPECT_FALSE(std::signbit(value));
            } else {
                EXPECT_EQ(value, -7.0F);
            }
        }
    }
}

TEST(CpuGemmPackedB, ValidatesMetadataEvenWithEmptyOutput) {
    if (!CanExecutePackedAvx2()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }
    cpu::detail::PackedGemmF32Args packed{
            .gemm = cpu::detail::GemmArgs{
                    .a = nullptr,
                    .b = nullptr,
                    .c = nullptr,
                    .m = 9,
                    .n = 0,
                    .k = 0,
                    .a_m_stride = 0,
                    .a_k_stride = 0,
                    .b_k_stride = 0,
                    .b_n_stride = 0,
                    .c_m_stride = 0,
                    .c_n_stride = 0,
            },
            .logical_n = 16,
            .n_blocks = 1,
    };
    EXPECT_TRUE(cpu::detail::RunGemmA32B32PackedB(packed).ok());
    EXPECT_TRUE(cpu::detail::RunGemmA32B32PackedBReference(packed).ok());
    packed.n_blocks = 0;
    EXPECT_EQ(cpu::detail::RunGemmA32B32PackedB(packed), StatusCode::kInvalidArgument);
    EXPECT_EQ(cpu::detail::RunGemmA32B32PackedBReference(packed), StatusCode::kInvalidArgument);
}

TEST(CpuGemmPackedB, RejectsInconsistentArtifactMetadata) {
    if (!CanExecutePackedAvx2()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }

    constexpr int64_t n = 33;
    constexpr int64_t k = 129;
    std::vector<float> lhs(static_cast<size_t>(k));
    std::vector<float> weights(static_cast<size_t>(n * k));
    std::vector<float> output(static_cast<size_t>(n), 3.0F);
    Fill(lhs);
    Fill(weights);

    const KernelSelector selector{
            .device_type = DeviceType::kCPU,
            .act_dtype = DataType::Float32(),
            .output_dtype = DataType::Float32(),
            .weight_dtype = DataType::Float32(),
            .weight_format = WeightFormat::kPacked,
            .phase = ExecPhase::kBoth,
    };
    auto artifact = PackBpanel(n, k, weights, selector);
    ASSERT_NE(artifact, nullptr);
    const auto* const packed_data =
            static_cast<const float*>(artifact->storage().data());
    const int64_t n_blocks = n / cpu::kCpuBPanelF32Kc512Nr16NR +
                             (n % cpu::kCpuBPanelF32Kc512Nr16NR != 0);
    const cpu::detail::PackedGemmF32Args base{
            .gemm = cpu::detail::GemmArgs{
                    .a = reinterpret_cast<const std::byte*>(lhs.data()),
                    .b = nullptr,
                    .c = reinterpret_cast<std::byte*>(output.data()),
                    .m = 1,
                    .n = n,
                    .k = k,
                    .a_m_stride = k,
                    .a_k_stride = 1,
                    .b_k_stride = 0,
                    .b_n_stride = 0,
                    .c_m_stride = n,
                    .c_n_stride = 1,
            },
            .packed_b = reinterpret_cast<const std::byte*>(packed_data),
            .packed_nbytes = artifact->storage().nbytes(),
            .logical_n = n,
            .logical_k = k,
            .weight_n_offset = 0,
            .n_blocks = n_blocks,
    };
    ASSERT_TRUE(cpu::detail::RunGemmA32B32PackedB(base).ok());

    auto wrong_blocks = base;
    wrong_blocks.n_blocks += 1;
    EXPECT_FALSE(cpu::detail::RunGemmA32B32PackedB(wrong_blocks).ok());
    EXPECT_FALSE(cpu::detail::RunGemmA32B32PackedBReference(wrong_blocks).ok());

    auto wrong_bytes = base;
    wrong_bytes.packed_nbytes += sizeof(float);
    EXPECT_FALSE(cpu::detail::RunGemmA32B32PackedB(wrong_bytes).ok());
    EXPECT_FALSE(cpu::detail::RunGemmA32B32PackedBReference(wrong_bytes).ok());

    auto wrong_logical_k = base;
    wrong_logical_k.logical_k += 1;
    EXPECT_FALSE(cpu::detail::RunGemmA32B32PackedB(wrong_logical_k).ok());
    EXPECT_FALSE(cpu::detail::RunGemmA32B32PackedBReference(wrong_logical_k).ok());

    auto misaligned = base;
    misaligned.packed_b = reinterpret_cast<const std::byte*>(packed_data + 1);
    EXPECT_FALSE(cpu::detail::RunGemmA32B32PackedB(misaligned).ok());
    EXPECT_FALSE(cpu::detail::RunGemmA32B32PackedBReference(misaligned).ok());
}

struct PackedBlockedShape {
    int64_t m;
    int64_t n;
    int64_t k;
};

std::string PackedBlockedShapeName(const testing::TestParamInfo<PackedBlockedShape>& info) {
    return "M" + std::to_string(info.param.m) + "K" +
           std::to_string(info.param.k) + "N" + std::to_string(info.param.n);
}

class CpuGemmPackedBBlockedBoundaries : public testing::TestWithParam<PackedBlockedShape> {};

TEST_P(CpuGemmPackedBBlockedBoundaries, MatchesReferenceAcrossTileAndBlockEdges) {
    if (!CanExecutePackedAvx2()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }
    // weight_n_offset = 16 keeps the blocked admission (NR-aligned slice)
    // while exercising a non-zero logical N offset into the artifact.
    const PackedBlockedShape test_case = GetParam();
    ExpectPackedDriverMatchesReference(test_case.m, test_case.n, test_case.k,
                                       test_case.n + 16, 16,
                                       &cpu::detail::RunGemmA32B32PackedBBlocked);
}

INSTANTIATE_TEST_SUITE_P(
        BlockedTileEdges, CpuGemmPackedBBlockedBoundaries,
        testing::Values(
                // 6/4/2-row decomposition edges inside one 48-row M block plus
                // the 48-row block boundary and the single odd scan row.
                PackedBlockedShape{9, 17, 33},
                PackedBlockedShape{15, 19, 33},
                PackedBlockedShape{17, 33, 35},
                PackedBlockedShape{47, 19, 33},
                PackedBlockedShape{48, 33, 35},
                PackedBlockedShape{49, 19, 33},
                PackedBlockedShape{63, 33, 513},
                PackedBlockedShape{65, 17, 513}),
        PackedBlockedShapeName);

StatusOr<const KernelDef*> FindRegisteredLinearBpanelCandidate() {
    KernelRegistry& global = KernelRegistry::Global();
    AM_RETURN_IF_ERROR(global.Freeze());
    AM_ASSIGN_OR_RETURN(const auto registered, global.FindByOpType(OpType::kLinear));
    const auto candidate = std::find_if(
            registered.begin(), registered.end(), [](const KernelDef* descriptor) {
                return descriptor->name == "cpu::linear_f32_w32_packed_bpanel_candidate";
            });
    if (candidate == registered.end()) {
        return Status::NotFound("Packed-B Linear candidate descriptor is not registered");
    }
    return *candidate;
}

TEST(CpuGemmPackedB, RegisteredLinearCandidateAcceptsZeroRows) {
    if (!CanExecutePackedAvx2()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }
    const auto candidate = FindRegisteredLinearBpanelCandidate();
    ASSERT_TRUE(candidate.ok()) << candidate.status().ToString();

    constexpr int64_t k = cpu::kCpuBPanelF32Kc512Nr16KC;
    constexpr int64_t n = cpu::kCpuBPanelF32Kc512Nr16NR;
    constexpr size_t alignment = cpu::kCpuBPanelF32Kc512Nr16Alignment;
    alignas(alignment) static constexpr std::array<float, k * n> panel{};
    const int64_t weight_shape[] = {n, k};
    const int64_t input_shape[] = {0, k};
    const int64_t output_shape[] = {0, n};
    const int64_t input_strides[] = {k, 1};
    const int64_t output_strides[] = {n, 1};
    const auto dtype = DataType::Float32();
    const std::array inputs{TensorView(nullptr, dtype, input_shape, input_strides)};
    const std::array outputs{MutableTensorView(nullptr, dtype, output_shape, output_strides)};
    const KernelParamsBuildContext binding{
            .inputs = inputs,
            .outputs = outputs,
            .packed_weight = PackedWeightView{
                    .data = panel.data(),
                    .nbytes = sizeof(panel),
                    .logical_dtype = dtype,
                    .logical_shape = weight_shape,
                    .recipe_layout = cpu::kCpuBPanelF32Kc512Nr16Layout,
                    .recipe_alignment = alignment,
                    .alignment = alignment,
            },
    };

    alignas(std::max_align_t) std::array<std::byte, kMaxKernelParamsSize> params{};
    const Status bound = (*candidate)->params_builder(binding, params.data());
    ASSERT_TRUE(bound.ok()) << bound.ToString();
    const Status executed = (*candidate)->kernel_func(KernelContext{
            .device_type = DeviceType::kCPU,
            .kernel_params = params.data(),
    });
    EXPECT_TRUE(executed.ok()) << executed.ToString();
}

TEST(CpuGemmPackedB, RegisteredCandidateDescriptorPacksAndExecutes) {
    if (!CanExecutePackedAvx2()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }
    const auto capabilities = cpu::DetectCpuCapabilities();
    ASSERT_TRUE(capabilities.ok()) << capabilities.status().ToString();
    const auto candidate = FindRegisteredLinearBpanelCandidate();
    ASSERT_TRUE(candidate.ok()) << candidate.status().ToString();

    KernelRegistry isolated_registry;
    ASSERT_TRUE(isolated_registry.Register(**candidate).ok());
    ASSERT_TRUE(isolated_registry.Freeze().ok());
    const KernelSelector selector{
            .device_type = DeviceType::kCPU,
            .act_dtype = DataType::Float32(),
            .output_dtype = DataType::Float32(),
            .weight_dtype = DataType::Float32(),
            .weight_format = WeightFormat::kPacked,
            .phase = ExecPhase::kBoth,
    };
    const auto resolved_descriptor = cpu::internal::ResolveEligibleDescriptor(
            isolated_registry, OpType::kLinear, selector,
            capabilities->effective_features);
    ASSERT_TRUE(resolved_descriptor.ok()) << resolved_descriptor.status().ToString();
    ASSERT_EQ((*resolved_descriptor)->name,
              "cpu::linear_f32_w32_packed_bpanel_candidate");

    const auto candidate_recipe = cpu::internal::ResolvePackingRecipeFromRegistry(
            isolated_registry, OpType::kLinear, selector,
            capabilities->effective_features);
    ASSERT_TRUE(candidate_recipe.ok()) << candidate_recipe.status().ToString();
    EXPECT_EQ(*candidate_recipe, (*resolved_descriptor)->packing_recipe);

    constexpr int64_t m = 9;
    constexpr int64_t n = 32;
    constexpr int64_t k = 33;
    const int64_t input_shape[] = {m, k};
    const int64_t input_strides[] = {k, 1};
    const int64_t weight_shape[] = {n, k};
    const int64_t weight_strides[] = {k, 1};
    const int64_t output_shape[] = {m, n};
    const int64_t output_stride = n + 3;
    const int64_t output_strides[] = {output_stride, 1};
    std::vector<float> input(static_cast<size_t>(m * k));
    std::vector<float> weights(static_cast<size_t>(n * k));
    std::vector<float> output(static_cast<size_t>(m * output_stride), -9.0F);
    std::vector<float> expected(static_cast<size_t>(m * output_stride), 17.0F);
    Fill(input);
    Fill(weights);
    const TensorView input_view(
            input.data(), DataType::Float32(), input_shape, input_strides);
    const TensorView weight_view(
            weights.data(), DataType::Float32(), weight_shape, weight_strides);
    const std::array<TensorView, 1> components{weight_view};
    auto packed = cpu::internal::PackWeightsWithRecipe(
            OpType::kLinear, components, selector, *candidate_recipe, test::TestCpuAllocator());
    ASSERT_TRUE(packed.ok()) << packed.status().ToString();
    ASSERT_EQ((*packed)->recipe(), *candidate_recipe);
    const PackedWeightView packed_view{
            .data = (*packed)->storage().data(),
            .nbytes = (*packed)->storage().nbytes(),
            .logical_dtype = (*packed)->logical_dtype(),
            .logical_shape = (*packed)->logical_shape(),
            .recipe_layout = (*packed)->recipe().layout,
            .recipe_alignment = (*packed)->recipe().alignment,
            .alignment = (*packed)->storage().alignment(),
    };
    const std::array<MutableTensorView, 1> outputs{
            MutableTensorView(output.data(), DataType::Float32(),
                              output_shape, output_strides)};
    alignas(std::max_align_t) std::array<std::byte, kMaxKernelParamsSize> params{};
    ASSERT_TRUE((*resolved_descriptor)->params_builder(KernelParamsBuildContext{
                                                               .inputs = std::span<const TensorView>(&input_view, 1),
                                                               .outputs = outputs,
                                                               .packed_weight = packed_view,
                                                       },
                                                       params.data())
                        .ok());
    ASSERT_TRUE((*resolved_descriptor)->kernel_func(KernelContext{
                                                            .device_type = DeviceType::kCPU,
                                                            .kernel_params = params.data(),
                                                    })
                        .ok());

    const cpu::detail::GemmArgs reference = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(input.data()),
            .b = reinterpret_cast<const std::byte*>(weights.data()),
            .c = reinterpret_cast<std::byte*>(expected.data()),
            .m = m,
            .n = n,
            .k = k,
            .a_m_stride = k,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = k,
            .c_m_stride = output_stride,
            .c_n_stride = 1,
    };
    cpu::detail::RunGemmA32B32Reference(reference);
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = 0; col < n; ++col) {
            const size_t index = static_cast<size_t>(row * output_stride + col);
            EXPECT_NEAR(output[index], expected[index], 2.0e-3F)
                    << "row=" << row << " col=" << col;
        }
        for (int64_t col = n; col < output_stride; ++col) {
            EXPECT_EQ(output[static_cast<size_t>(row * output_stride + col)], -9.0F)
                    << "output guard row=" << row << " col=" << col;
        }
    }
}

#endif

} // namespace
