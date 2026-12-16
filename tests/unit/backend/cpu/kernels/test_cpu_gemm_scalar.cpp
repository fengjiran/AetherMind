#include "backend/cpu/kernels/gemm/gemm_a32_b32_policy.h"
#include "backend/cpu/kernels/gemm/gemm_internal.h"
#include "inference/test_malloc_interposer.h"
#include "test_cpu_gemm_helpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace aethermind;
using namespace aethermind::test;

enum class RhsLayout {
    kNContiguous,
    kKContiguous,
};

struct ScalarFastPathCase {
    RhsLayout layout;
    int64_t m;
    int64_t k;
    int64_t n;
};

std::string ScalarFastPathCaseName(const testing::TestParamInfo<ScalarFastPathCase>& info) {
    return std::string{info.param.layout == RhsLayout::kNContiguous ? "NContiguous" : "KContiguous"} +
           "M" + std::to_string(info.param.m) + "K" + std::to_string(info.param.k) + "N" +
           std::to_string(info.param.n);
}

class CPUKernelGemmScalarFastPathTest : public testing::TestWithParam<ScalarFastPathCase> {};

TEST_P(CPUKernelGemmScalarFastPathTest, MatchesDoubleReferenceWithinF32ErrorBudget) {
    const ScalarFastPathCase test_case = GetParam();
    const int64_t lhs_m_stride = test_case.k + 3;
    const int64_t rhs_k_stride =
            test_case.layout == RhsLayout::kNContiguous ? test_case.n + 5 : 1;
    const int64_t rhs_n_stride =
            test_case.layout == RhsLayout::kNContiguous ? 1 : test_case.k + 5;
    const int64_t output_m_stride = test_case.n + 4;
    std::vector<float> lhs(static_cast<size_t>(test_case.m * lhs_m_stride));
    std::vector<float> rhs(static_cast<size_t>(test_case.layout == RhsLayout::kNContiguous
                                                       ? test_case.k * rhs_k_stride
                                                       : test_case.n * rhs_n_stride));
    std::vector<float> candidate_output(static_cast<size_t>(test_case.m * output_m_stride), 31.0F);
    std::vector<float> reference_output(static_cast<size_t>(test_case.m * output_m_stride), -17.0F);
    FillValues(lhs);
    FillValues(rhs);

    const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(candidate_output.data()),
            .m = test_case.m,
            .n = test_case.n,
            .k = test_case.k,
            .a_m_stride = lhs_m_stride,
            .a_k_stride = 1,
            .b_k_stride = rhs_k_stride,
            .b_n_stride = rhs_n_stride,
            .c_m_stride = output_m_stride,
            .c_n_stride = 1,
    };
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
    ExpectGemmNearReference(candidate_args, reference_args, &cpu::detail::RunGemmA32B32Scalar, 1.0e-4F, 1.0e-4F);
    for (int64_t row = 0; row < test_case.m; ++row) {
        for (int64_t col = test_case.n; col < output_m_stride; ++col) {
            EXPECT_EQ(candidate_output[static_cast<size_t>(row * output_m_stride + col)], 31.0F)
                    << "row=" << row << " padding_col=" << col;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
        FastPathBoundaries,
        CPUKernelGemmScalarFastPathTest,
        testing::Values(
                ScalarFastPathCase{RhsLayout::kNContiguous, 1, 1, 1},
                ScalarFastPathCase{RhsLayout::kNContiguous, 1, 31, 5},
                ScalarFastPathCase{RhsLayout::kNContiguous, 1, 32, 31},
                ScalarFastPathCase{RhsLayout::kNContiguous, 1, 33, 33},
                ScalarFastPathCase{RhsLayout::kNContiguous, 2, 31, 2},
                ScalarFastPathCase{RhsLayout::kNContiguous, 3, 32, 3},
                ScalarFastPathCase{RhsLayout::kNContiguous, 4, 33, 4},
                ScalarFastPathCase{RhsLayout::kNContiguous, 5, 257, 129},
                ScalarFastPathCase{RhsLayout::kNContiguous, 6, 129, 65},
                ScalarFastPathCase{RhsLayout::kNContiguous, 7, 127, 5},
                ScalarFastPathCase{RhsLayout::kNContiguous, 8, 128, 31},
                ScalarFastPathCase{RhsLayout::kNContiguous, 10, 33, 5},
                ScalarFastPathCase{RhsLayout::kNContiguous, 11, 33, 5},
                ScalarFastPathCase{RhsLayout::kNContiguous, 16, 129, 32},
                ScalarFastPathCase{RhsLayout::kNContiguous, 17, 33, 33},
                ScalarFastPathCase{RhsLayout::kNContiguous, 17, 4096, 5},
                ScalarFastPathCase{RhsLayout::kNContiguous, 1, 129, 63},
                ScalarFastPathCase{RhsLayout::kNContiguous, 1, 257, 64},
                ScalarFastPathCase{RhsLayout::kNContiguous, 1, 4097, 65},
                ScalarFastPathCase{RhsLayout::kNContiguous, 2, 129, 127},
                ScalarFastPathCase{RhsLayout::kNContiguous, 3, 257, 128},
                ScalarFastPathCase{RhsLayout::kNContiguous, 4, 513, 129},
                ScalarFastPathCase{RhsLayout::kNContiguous, 7, 127, 65},
                ScalarFastPathCase{RhsLayout::kNContiguous, 8, 128, 64},
                ScalarFastPathCase{RhsLayout::kNContiguous, 9, 129, 65},
                ScalarFastPathCase{RhsLayout::kNContiguous, 10, 257, 127},
                ScalarFastPathCase{RhsLayout::kNContiguous, 11, 255, 128},
                ScalarFastPathCase{RhsLayout::kNContiguous, 16, 257, 129},
                ScalarFastPathCase{RhsLayout::kNContiguous, 17, 129, 65},
                ScalarFastPathCase{RhsLayout::kNContiguous, 2, 32, 33},
                ScalarFastPathCase{RhsLayout::kNContiguous, 3, 128, 59},
                ScalarFastPathCase{RhsLayout::kNContiguous, 3, 129, 59},
                ScalarFastPathCase{RhsLayout::kNContiguous, 3, 128, 60},
                ScalarFastPathCase{RhsLayout::kNContiguous, 9, 128, 59},
                ScalarFastPathCase{RhsLayout::kKContiguous, 1, 1, 1},
                ScalarFastPathCase{RhsLayout::kKContiguous, 1, 31, 5},
                ScalarFastPathCase{RhsLayout::kKContiguous, 1, 32, 31},
                ScalarFastPathCase{RhsLayout::kKContiguous, 1, 33, 33},
                ScalarFastPathCase{RhsLayout::kKContiguous, 2, 31, 2},
                ScalarFastPathCase{RhsLayout::kKContiguous, 2, 32, 32},
                ScalarFastPathCase{RhsLayout::kKContiguous, 3, 31, 33},
                ScalarFastPathCase{RhsLayout::kKContiguous, 3, 32, 3},
                ScalarFastPathCase{RhsLayout::kKContiguous, 3, 32, 32},
                ScalarFastPathCase{RhsLayout::kKContiguous, 3, 33, 33},
                ScalarFastPathCase{RhsLayout::kKContiguous, 4, 31, 33},
                ScalarFastPathCase{RhsLayout::kKContiguous, 4, 33, 4},
                ScalarFastPathCase{RhsLayout::kKContiguous, 5, 32, 32},
                ScalarFastPathCase{RhsLayout::kKContiguous, 7, 127, 5},
                ScalarFastPathCase{RhsLayout::kKContiguous, 8, 128, 31},
                ScalarFastPathCase{RhsLayout::kKContiguous, 8, 129, 130},
                ScalarFastPathCase{RhsLayout::kKContiguous, 9, 31, 32},
                ScalarFastPathCase{RhsLayout::kKContiguous, 9, 32, 32},
                ScalarFastPathCase{RhsLayout::kKContiguous, 9, 257, 95},
                ScalarFastPathCase{RhsLayout::kKContiguous, 10, 33, 5},
                ScalarFastPathCase{RhsLayout::kKContiguous, 11, 33, 5},
                ScalarFastPathCase{RhsLayout::kKContiguous, 16, 129, 32},
                ScalarFastPathCase{RhsLayout::kKContiguous, 17, 33, 33},
                ScalarFastPathCase{RhsLayout::kKContiguous, 17, 4096, 5}),
        ScalarFastPathCaseName);

TEST(CPUKernelGemmScalar, KContiguousMultiRowPaddedAndUnalignedMatchesReference) {
    constexpr int64_t m = 3;
    constexpr int64_t k = 5;
    constexpr int64_t n = 5;
    constexpr int64_t lhs_m_stride = 7;
    constexpr int64_t weight_row_stride = 8;
    constexpr int64_t output_m_stride = 7;
    std::array<float, 21> lhs_storage{};
    std::array<float, n * weight_row_stride + 1> rhs_storage{};
    std::array<float, 22> candidate_storage{};
    std::array<float, 22> reference_storage{};
    for (size_t index = 0; index < lhs_storage.size(); ++index) {
        lhs_storage[index] = TestValue(index);
    }
    for (size_t index = 0; index < rhs_storage.size(); ++index) {
        rhs_storage[index] = TestValue(index + 19U);
    }
    candidate_storage.fill(19.0F);
    reference_storage.fill(-23.0F);

    const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs_storage.data() + 1),
            .b = reinterpret_cast<const std::byte*>(rhs_storage.data() + 1),
            .c = reinterpret_cast<std::byte*>(candidate_storage.data() + 1),
            .m = m,
            .n = n,
            .k = k,
            .a_m_stride = lhs_m_stride,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = weight_row_stride,
            .c_m_stride = output_m_stride,
            .c_n_stride = 1,
    };
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_storage.data() + 1);
    ExpectGemmNearReference(candidate_args, reference_args, &cpu::detail::RunGemmA32B32Scalar, 1.0e-4F, 1.0e-4F);
    EXPECT_EQ(candidate_storage.front(), 19.0F);
    EXPECT_EQ(reference_storage.front(), -23.0F);
}

TEST(CPUKernelGemmScalar, NContiguousMultiRowPaddedAndUnalignedMatchesReference) {
    constexpr int64_t m = 3;
    constexpr int64_t k = 5;
    constexpr int64_t n = 5;
    constexpr int64_t lhs_m_stride = 7;
    constexpr int64_t rhs_k_stride = 8;
    constexpr int64_t output_m_stride = 7;
    std::array<float, 21> lhs_storage{};
    std::array<float, k * rhs_k_stride + 1> rhs_storage{};
    std::array<float, 22> candidate_storage{};
    std::array<float, 22> reference_storage{};
    for (size_t index = 0; index < lhs_storage.size(); ++index) {
        lhs_storage[index] = TestValue(index);
    }
    for (size_t index = 0; index < rhs_storage.size(); ++index) {
        rhs_storage[index] = TestValue(index + 31U);
    }

    const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs_storage.data() + 1),
            .b = reinterpret_cast<const std::byte*>(rhs_storage.data() + 1),
            .c = reinterpret_cast<std::byte*>(candidate_storage.data() + 1),
            .m = m,
            .n = n,
            .k = k,
            .a_m_stride = lhs_m_stride,
            .a_k_stride = 1,
            .b_k_stride = rhs_k_stride,
            .b_n_stride = 1,
            .c_m_stride = output_m_stride,
            .c_n_stride = 1,
    };
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_storage.data() + 1);
    ExpectGemmNearReference(candidate_args, reference_args, &cpu::detail::RunGemmA32B32Scalar, 1.0e-4F, 1.0e-4F);
}

TEST(CPUKernelGemmScalar, NContiguousBlocksOverwriteNanOutputAndPreserveUnalignedGuards) {
    constexpr int64_t m = 11;
    constexpr int64_t k = 513;
    constexpr int64_t n = 129;
    constexpr int64_t lhs_m_stride = k + 3;
    constexpr int64_t rhs_k_stride = n + 13;
    constexpr int64_t output_m_stride = n + 7;
    constexpr float guard = 937.25F;
    std::vector<float> lhs(static_cast<size_t>(m * lhs_m_stride + 2), guard);
    std::vector<float> rhs(static_cast<size_t>(k * rhs_k_stride + 2), guard);
    std::vector<float> output(static_cast<size_t>(m * output_m_stride + 2), guard);
    auto reference_output = output;
    std::mt19937 random(20261117);
    std::uniform_real_distribution<float> distribution(-0.75F, 0.75F);
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t inner = 0; inner < k; ++inner) {
            lhs[static_cast<size_t>(1 + row * lhs_m_stride + inner)] = distribution(random);
        }
        for (int64_t col = 0; col < n; ++col) {
            output[static_cast<size_t>(1 + row * output_m_stride + col)] =
                    std::numeric_limits<float>::quiet_NaN();
        }
    }
    for (int64_t inner = 0; inner < k; ++inner) {
        for (int64_t col = 0; col < n; ++col) {
            rhs[static_cast<size_t>(1 + inner * rhs_k_stride + col)] = distribution(random);
        }
    }
    const auto original_lhs = lhs;
    const auto original_rhs = rhs;
    const cpu::detail::GemmArgs args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data() + 1),
            .b = reinterpret_cast<const std::byte*>(rhs.data() + 1),
            .c = reinterpret_cast<std::byte*>(output.data() + 1),
            .m = m,
            .n = n,
            .k = k,
            .a_m_stride = lhs_m_stride,
            .a_k_stride = 1,
            .b_k_stride = rhs_k_stride,
            .b_n_stride = 1,
            .c_m_stride = output_m_stride,
            .c_n_stride = 1,
    };
    auto reference_args = args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_output.data() + 1);
    ExpectGemmNearReference(args, reference_args, &cpu::detail::RunGemmA32B32Scalar, 1.0e-4F, 1.0e-4F);
    EXPECT_EQ(lhs, original_lhs);
    EXPECT_EQ(rhs, original_rhs);
    EXPECT_EQ(output.front(), guard);
    EXPECT_EQ(output.back(), guard);
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = n; col < output_m_stride; ++col) {
            EXPECT_EQ(output[static_cast<size_t>(1 + row * output_m_stride + col)], guard);
        }
    }
    const auto first_output = output;
    cpu::detail::RunGemmA32B32Scalar(args);
    EXPECT_EQ(output, first_output);
}

TEST(CPUKernelGemmScalar, NContiguousPreservesAscendingKAccumulation) {
    constexpr int64_t k = 257;
    constexpr int64_t n = 257;
    std::vector<float> rhs(static_cast<size_t>(k * n), 0.0F);
    for (int64_t col = 0; col < n; ++col) {
        // Independently summing K tiles would lose the +1 at K=129 before
        // cancellation with K=0, whereas carrying the accumulator yields 2.
        rhs[static_cast<size_t>(col)] = 33554432.0F;
        rhs[static_cast<size_t>(128 * n + col)] = -33554432.0F;
        rhs[static_cast<size_t>(129 * n + col)] = 1.0F;
        rhs[static_cast<size_t>(256 * n + col)] = 1.0F;
    }
    for (const int64_t m: {1, 8}) {
        std::vector<float> lhs(m * k, 1.0F);
        std::vector<float> output(m * n, std::numeric_limits<float>::quiet_NaN());
        cpu::detail::RunGemmA32B32Scalar(cpu::detail::GemmArgs{
                .a = reinterpret_cast<const std::byte*>(lhs.data()),
                .b = reinterpret_cast<const std::byte*>(rhs.data()),
                .c = reinterpret_cast<std::byte*>(output.data()),
                .m = m,
                .n = n,
                .k = k,
                .a_m_stride = k,
                .a_k_stride = 1,
                .b_k_stride = n,
                .b_n_stride = 1,
                .c_m_stride = n,
                .c_n_stride = 1,
        });
        for (float value: output) {
            EXPECT_FLOAT_EQ(value, 2.0F);
        }
    }
}

class CPUKernelGemmScalarPrefillTest : public testing::TestWithParam<int64_t> {};

// Covers both the small-M range (M=3) and the generic-M range (M=9) that now
// share the transposed-panel driver.
TEST_P(CPUKernelGemmScalarPrefillTest, KContiguousCarriesSumsAcrossPanels) {
    const int64_t m = GetParam();
    constexpr int64_t n = 65;
    constexpr int64_t k = 257;
    std::vector<float> lhs(static_cast<size_t>(m * k), 1.0F);
    std::vector<float> rhs(n * k, 0.0F);
    std::vector<float> output(static_cast<size_t>(m * n), std::numeric_limits<float>::quiet_NaN());
    for (int64_t col = 0; col < n; ++col) {
        float* weight = rhs.data() + col * k;
        weight[0] = 33554432.0F;
        weight[128] = -33554432.0F;
        weight[129] = 1.0F;
        weight[256] = static_cast<float>(col);
    }
    const cpu::detail::GemmArgs args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(output.data()),
            .m = m,
            .n = n,
            .k = k,
            .a_m_stride = k,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = k,
            .c_m_stride = n,
            .c_n_stride = 1,
    };
    cpu::detail::RunGemmA32B32Scalar(args);
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = 0; col < n; ++col) {
            EXPECT_EQ(output[static_cast<size_t>(row * n + col)], static_cast<float>(col + 1));
        }
    }
}

INSTANTIATE_TEST_SUITE_P(PrefillRowRanges, CPUKernelGemmScalarPrefillTest,
                         testing::Values(3, 9));

TEST(CPUKernelGemmScalar, NContiguousBlockedSteadyStateDoesNotAllocate) {
    if (!test::MallocInterposerAvailable()) {
        GTEST_SKIP() << "malloc interposition is unavailable in this build";
    }
    constexpr int64_t m = 11;
    constexpr int64_t k = 257;
    constexpr int64_t n = 257;
    std::vector<float> lhs(static_cast<size_t>(m * k), 0.5F);
    std::vector<float> rhs(static_cast<size_t>(k * n), -0.25F);
    std::vector<float> output(static_cast<size_t>(m * n));
    const cpu::detail::GemmArgs args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(output.data()),
            .m = m,
            .n = n,
            .k = k,
            .a_m_stride = k,
            .a_k_stride = 1,
            .b_k_stride = n,
            .b_n_stride = 1,
            .c_m_stride = n,
            .c_n_stride = 1,
    };
    cpu::detail::RunGemmA32B32Scalar(args);
    test::BeginMallocCallCounting();
    cpu::detail::RunGemmA32B32Scalar(args);
    const auto counts = test::EndMallocCallCounting();
    EXPECT_EQ(counts.malloc_calls, 0U);
    EXPECT_EQ(counts.calloc_calls, 0U);
    EXPECT_EQ(counts.realloc_calls, 0U);
    EXPECT_EQ(counts.free_calls, 0U);
    EXPECT_EQ(counts.aligned_alloc_calls, 0U);
    EXPECT_EQ(counts.posix_memalign_calls, 0U);
    EXPECT_EQ(counts.memalign_calls, 0U);
}

TEST(CPUKernelGemmScalar, FallsBackToReferenceForNonCanonicalStrides) {
    constexpr int64_t m = 2;
    constexpr int64_t n = 3;
    constexpr int64_t k = 3;
    std::array<float, 18> lhs{};
    std::array<float, 28> rhs{};
    std::array<float, 20> candidate_output{};
    std::array<float, 20> reference_output{};
    for (size_t index = 0; index < lhs.size(); ++index) {
        lhs[index] = TestValue(index);
    }
    for (size_t index = 0; index < rhs.size(); ++index) {
        rhs[index] = TestValue(index + 7U);
    }

    const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(candidate_output.data()),
            .m = m,
            .n = n,
            .k = k,
            .a_m_stride = 9,
            .a_k_stride = 2,
            .b_k_stride = 7,
            .b_n_stride = 2,
            .c_m_stride = 10,
            .c_n_stride = 3,
    };
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
    ExpectGemmNearReference(candidate_args, reference_args, &cpu::detail::RunGemmA32B32Scalar, 1.0e-4F, 1.0e-4F);
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = 0; col < n; ++col) {
            EXPECT_EQ(reinterpret_cast<const float*>(candidate_args.c)[row * candidate_args.c_m_stride +
                                                                       col * candidate_args.c_n_stride],
                      reinterpret_cast<const float*>(reference_args.c)[row * reference_args.c_m_stride +
                                                                       col * reference_args.c_n_stride]);
        }
    }
}

TEST(CPUKernelGemmScalar, M1NonUnitOutputStrideFallsBackToReference) {
    constexpr int64_t n = 3;
    constexpr int64_t k = 3;
    constexpr std::array<float, k> lhs = {1.0F, -2.0F, 0.5F};
    constexpr std::array<float, n * k> rhs = {
            2.0F,
            1.0F,
            -1.0F,
            -0.5F,
            3.0F,
            4.0F,
            1.5F,
            -2.0F,
            0.25F,
    };
    std::array<float, 9> candidate_output{};
    std::array<float, 9> reference_output{};
    const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(candidate_output.data()),
            .m = 1,
            .n = n,
            .k = k,
            .a_m_stride = k,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = k,
            .c_m_stride = n * 3,
            .c_n_stride = 3,
    };
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
    ExpectGemmNearReference(candidate_args, reference_args, &cpu::detail::RunGemmA32B32Scalar, 1.0e-4F, 1.0e-4F);
    for (int64_t col = 0; col < n; ++col) {
        EXPECT_EQ(candidate_output[static_cast<size_t>(col * candidate_args.c_n_stride)],
                  reference_output[static_cast<size_t>(col * reference_args.c_n_stride)]);
    }
}

TEST(CPUKernelGemmScalar, ZeroInnerDimensionWritesPositiveZeroWithoutInputs) {
    std::array<float, 13> output{};
    output.fill(-7.0F);
    cpu::detail::RunGemmA32B32Scalar(cpu::detail::GemmArgs{
            .a = nullptr,
            .b = nullptr,
            .c = reinterpret_cast<std::byte*>(output.data()),
            .m = 3,
            .n = 3,
            .k = 0,
            .a_m_stride = 0,
            .a_k_stride = 0,
            .b_k_stride = 0,
            .b_n_stride = 0,
            .c_m_stride = 5,
            .c_n_stride = 1,
    });
    for (int64_t row = 0; row < 3; ++row) {
        for (int64_t col = 0; col < 3; ++col) {
            const size_t output_index = static_cast<size_t>(row * 5 + col);
            EXPECT_EQ(output[output_index], 0.0F);
            EXPECT_FALSE(std::signbit(output[output_index]));
        }
    }
}

TEST(CPUKernelGemmScalar, ZeroOutputDimensionsAreNoOps) {
    cpu::detail::RunGemmA32B32Scalar(cpu::detail::GemmArgs{
            .a = nullptr,
            .b = nullptr,
            .c = nullptr,
            .m = 0,
            .n = 3,
            .k = 7,
            .a_m_stride = 0,
            .a_k_stride = 0,
            .b_k_stride = 0,
            .b_n_stride = 0,
            .c_m_stride = 0,
            .c_n_stride = 0,
    });

    cpu::detail::RunGemmA32B32Scalar(cpu::detail::GemmArgs{
            .a = nullptr,
            .b = nullptr,
            .c = nullptr,
            .m = 3,
            .n = 0,
            .k = 7,
            .a_m_stride = 0,
            .a_k_stride = 0,
            .b_k_stride = 0,
            .b_n_stride = 0,
            .c_m_stride = 0,
            .c_n_stride = 0,
    });
}

TEST(CPUKernelGemmScalar, OverwritesExistingOutput) {
    constexpr std::array<float, 3> lhs = {1.0F, -2.0F, 0.5F};
    constexpr std::array<float, 6> weights = {
            2.0F,
            1.0F,
            -1.0F,
            -0.5F,
            3.0F,
            4.0F,
    };
    std::array<float, 2> output = {101.0F, -101.0F};
    cpu::detail::RunGemmA32B32Scalar(cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(weights.data()),
            .c = reinterpret_cast<std::byte*>(output.data()),
            .m = 1,
            .n = 2,
            .k = 3,
            .a_m_stride = 3,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = 3,
            .c_m_stride = 2,
            .c_n_stride = 1,
    });
    EXPECT_FLOAT_EQ(output[0], -0.5F);
    EXPECT_FLOAT_EQ(output[1], -4.5F);
}


TEST(CPUKernelGemmScalar, AcceptsNullOutputForZeroColumns) {
    constexpr int64_t k = 16;
    const std::array<float, 9 * k> lhs{};
    for (const int64_t m: {2, 9}) {
        const cpu::detail::GemmArgs args = cpu::detail::GemmArgs{
                .a = reinterpret_cast<const std::byte*>(lhs.data()),
                .b = nullptr,
                .c = nullptr,
                .m = m,
                .n = 0,
                .k = k,
                .a_m_stride = k,
                .a_k_stride = 1,
                .b_k_stride = 1,
                .b_n_stride = k,
                .c_m_stride = 3,
                .c_n_stride = 1,
        };
        cpu::detail::RunGemmA32B32Scalar(args);
    }
}

TEST(CPUKernelGemmScalar, PreservesZeroDimensionSemantics) {
    std::array<float, 8> zero_output{};
    zero_output.fill(-7.0F);
    cpu::detail::RunGemmA32B32Scalar(cpu::detail::GemmArgs{
            .a = nullptr,
            .b = nullptr,
            .c = reinterpret_cast<std::byte*>(zero_output.data()),
            .m = 1,
            .n = 3,
            .k = 0,
            .a_m_stride = 0,
            .a_k_stride = 0,
            .b_k_stride = 0,
            .b_n_stride = 0,
            .c_m_stride = 5,
            .c_n_stride = 1,
    });
    for (int64_t col = 0; col < 3; ++col) {
        EXPECT_EQ(zero_output[static_cast<size_t>(col)], 0.0F);
        EXPECT_FALSE(std::signbit(zero_output[static_cast<size_t>(col)]));
    }

    cpu::detail::RunGemmA32B32Scalar(cpu::detail::GemmArgs{
            .a = nullptr,
            .b = nullptr,
            .c = nullptr,
            .m = 0,
            .n = 3,
            .k = 7,
            .a_m_stride = 0,
            .a_k_stride = 0,
            .b_k_stride = 0,
            .b_n_stride = 0,
            .c_m_stride = 0,
            .c_n_stride = 0,
    });
    cpu::detail::RunGemmA32B32Scalar(cpu::detail::GemmArgs{
            .a = nullptr,
            .b = nullptr,
            .c = nullptr,
            .m = 1,
            .n = 0,
            .k = 7,
            .a_m_stride = 0,
            .a_k_stride = 0,
            .b_k_stride = 0,
            .b_n_stride = 0,
            .c_m_stride = 0,
            .c_n_stride = 0,
    });
}

TEST(CPUKernelGemmScalar, HandlesLayoutOutsideAvx2Contract) {
    constexpr std::array<float, 6> lhs{1.0F, 99.0F, -2.0F, 99.0F, 0.5F, 99.0F};
    constexpr std::array<float, 6> rhs{2.0F, 1.0F, -1.0F, -0.5F, 3.0F, 4.0F};
    std::array<float, 2> actual{};
    std::array<float, 2> expected{};
    const auto args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(actual.data()),
            .m = 1,
            .n = 2,
            .k = 3,
            .a_m_stride = 1,
            .a_k_stride = 2,
            .b_k_stride = 2,
            .b_n_stride = 1,
            .c_m_stride = 2,
            .c_n_stride = 1,
    };
    EXPECT_EQ(cpu::detail::SelectF32Avx2RhsContiguity(args),
              cpu::detail::F32RhsContiguity::kUnsupported);
    cpu::detail::RunGemmA32B32Scalar(args);
    auto reference_args = args;
    reference_args.c = reinterpret_cast<std::byte*>(expected.data());
    cpu::detail::RunGemmA32B32Reference(reference_args);
    EXPECT_EQ(actual, expected);
}

} // namespace
