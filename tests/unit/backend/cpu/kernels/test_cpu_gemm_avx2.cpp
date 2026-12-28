#include "aethermind/backend/cpu/cpu_backend.h"
#include "aethermind/backend/cpu/cpu_packed_weight_layout.h"
#include "aethermind/backend/kernel_context.h"
#include "aethermind/base/macros.h"
#include "backend/cpu/cpu_backend_internal.h"
#include "backend/cpu/kernels/gemm/gemm_a32_b32_policy.h"
#include "backend/cpu/kernels/gemm/gemm_internal.h"
#include "test_cpu_gemm_helpers.h"
#include "test_utils/test_allocator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace aethermind;
using namespace aethermind::test;

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)

struct Avx2FastPathCase {
    int64_t k;
    int64_t n;
};

std::string Avx2FastPathCaseName(const testing::TestParamInfo<Avx2FastPathCase>& info) {
    return "K" + std::to_string(info.param.k) + "N" + std::to_string(info.param.n);
}

class CPUKernelGemmAvx2FastPathTest : public testing::TestWithParam<Avx2FastPathCase> {};

TEST_P(CPUKernelGemmAvx2FastPathTest, MatchesDoubleReferenceForKAndNTails) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    const Avx2FastPathCase test_case = GetParam();
    const int64_t weight_row_stride = test_case.k + 3;
    std::vector<float> lhs(static_cast<size_t>(test_case.k));
    std::vector<float> rhs(static_cast<size_t>((test_case.n - 1) * weight_row_stride + test_case.k));
    std::vector<float> candidate_output(static_cast<size_t>(test_case.n), 19.0F);
    std::vector<float> reference_output(static_cast<size_t>(test_case.n), -23.0F);
    FillValues(lhs);
    FillValues(rhs);

    const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(candidate_output.data()),
            .m = 1,
            .n = test_case.n,
            .k = test_case.k,
            .a_m_stride = test_case.k,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = weight_row_stride,
            .c_m_stride = test_case.n,
            .c_n_stride = 1,
    };
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
    ExpectGemmNearReference(candidate_args, reference_args,
                            &cpu::detail::RunGemmA32B32RhsKContigAvx2);
}

INSTANTIATE_TEST_SUITE_P(
        FastPathBoundaries,
        CPUKernelGemmAvx2FastPathTest,
        testing::Values(
                Avx2FastPathCase{1, 1},
                Avx2FastPathCase{7, 2},
                Avx2FastPathCase{8, 3},
                Avx2FastPathCase{9, 4},
                Avx2FastPathCase{15, 5},
                Avx2FastPathCase{16, 7},
                Avx2FastPathCase{17, 8},
                Avx2FastPathCase{31, 31},
                Avx2FastPathCase{32, 32},
                Avx2FastPathCase{33, 33},
                Avx2FastPathCase{127, 5},
                Avx2FastPathCase{128, 7},
                Avx2FastPathCase{129, 8},
                Avx2FastPathCase{1000, 6},
                Avx2FastPathCase{4095, 31},
                Avx2FastPathCase{4096, 32},
                Avx2FastPathCase{4097, 33}),
        Avx2FastPathCaseName);

TEST(CPUKernelGemmAvx2, SupportsPaddedUnalignedInputsAndOutputGuards) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    constexpr int64_t k = 17;
    constexpr int64_t n = 5;
    constexpr int64_t weight_row_stride = 23;
    std::vector<float> lhs_storage(static_cast<size_t>(k + 1));
    std::vector<float> rhs_storage(static_cast<size_t>(n * weight_row_stride + 1));
    std::vector<float> candidate_storage(static_cast<size_t>(n + 2), 31.0F);
    std::vector<float> reference_storage(static_cast<size_t>(n + 2), -37.0F);
    FillValues(lhs_storage);
    FillValues(rhs_storage);

    const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs_storage.data() + 1),
            .b = reinterpret_cast<const std::byte*>(rhs_storage.data() + 1),
            .c = reinterpret_cast<std::byte*>(candidate_storage.data() + 1),
            .m = 1,
            .n = n,
            .k = k,
            .a_m_stride = k,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = weight_row_stride,
            .c_m_stride = n,
            .c_n_stride = 1,
    };
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_storage.data() + 1);
    ExpectGemmNearReference(candidate_args, reference_args,
                            &cpu::detail::RunGemmA32B32RhsKContigAvx2);
    EXPECT_EQ(candidate_storage.front(), 31.0F);
    EXPECT_EQ(candidate_storage.back(), 31.0F);
    EXPECT_EQ(reference_storage.front(), -37.0F);
    EXPECT_EQ(reference_storage.back(), -37.0F);
}

TEST(CPUKernelGemmAvx2, NContigPaddedRowsAndTailsMatchReference) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    constexpr int64_t m = 7;
    constexpr int64_t k = 257;
    constexpr int64_t lhs_m_stride = k + 3;
    for (const int64_t n: {79, 129}) {
        const int64_t output_m_stride = n + 2;
        const int64_t rhs_k_stride = n + 4;
        std::vector<float> lhs(static_cast<size_t>(m * lhs_m_stride));
        std::vector<float> rhs(static_cast<size_t>(k * rhs_k_stride));
        std::vector<float> candidate_output(static_cast<size_t>(m * output_m_stride), 13.0F);
        std::vector<float> reference_output(static_cast<size_t>(m * output_m_stride), -17.0F);
        FillValues(lhs);
        FillValues(rhs);
        for (int64_t row = 0; row < m; ++row) {
            std::fill_n(candidate_output.data() + row * output_m_stride, n,
                        std::numeric_limits<float>::quiet_NaN());
        }

        const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
                .a = reinterpret_cast<const std::byte*>(lhs.data()),
                .b = reinterpret_cast<const std::byte*>(rhs.data()),
                .c = reinterpret_cast<std::byte*>(candidate_output.data()),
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
        reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
        ExpectGemmNearReference(candidate_args, reference_args,
                                &cpu::detail::RunGemmA32B32RhsNContigAvx2);
        for (int64_t row = 0; row < m; ++row) {
            for (int64_t col = n; col < output_m_stride; ++col) {
                EXPECT_EQ(candidate_output[static_cast<size_t>(row * output_m_stride + col)], 13.0F);
            }
        }
    }
}

TEST(CPUKernelGemmAvx2, NContigMacroBlocksPreserveResultsAndPadding) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    constexpr int64_t shapes[][4] = {{95, 127, 127, 132},
                                     {96, 128, 128, 133},
                                     {97, 129, 129, 134},
                                     {97, 259, 145, 150},
                                     {101, 257, 263, 268},
                                     {197, 129, 271, 276},
                                     {129, 129, 1, 3},
                                     {129, 129, 4, 7},
                                     {129, 129, 7, 10},
                                     {97, 2049, 3089, 3328}};
    constexpr float padding = 13.0F;
    for (const auto& [m, k, n, rhs_stride]: shapes) {
        SCOPED_TRACE(testing::Message() << "M=" << m << " K=" << k << " N=" << n);
        const int64_t lhs_stride = k + 3;
        const int64_t output_stride = n + 4;
        std::vector<float> lhs(static_cast<size_t>((m - 1) * lhs_stride + k));
        std::vector<float> rhs(static_cast<size_t>(1 + (k - 1) * rhs_stride + n));
        FillValues(lhs);
        FillValues(rhs);
        for (float& value: lhs) {
            value /= 7.0F;
        }
        for (float& value: rhs) {
            value /= 11.0F;
        }

        std::vector<float> actual(static_cast<size_t>(m * output_stride + 2), padding);
        for (int64_t row = 0; row < m; ++row) {
            std::fill_n(actual.data() + 1 + row * output_stride, n,
                        std::numeric_limits<float>::quiet_NaN());
        }
        auto reference = actual;
        const cpu::detail::GemmArgs args{
                .a = reinterpret_cast<const std::byte*>(lhs.data()),
                .b = reinterpret_cast<const std::byte*>(rhs.data() + 1),
                .c = reinterpret_cast<std::byte*>(actual.data() + 1),
                .m = m,
                .n = n,
                .k = k,
                .a_m_stride = lhs_stride,
                .a_k_stride = 1,
                .b_k_stride = rhs_stride,
                .b_n_stride = 1,
                .c_m_stride = output_stride,
                .c_n_stride = 1,
        };
        auto reference_args = args;
        reference_args.c = reinterpret_cast<std::byte*>(reference.data() + 1);
        ExpectGemmNearReference(args, reference_args, &RunGemmViaSelector);
        EXPECT_EQ(actual.front(), padding);
        EXPECT_EQ(actual.back(), padding);
        for (int64_t row = 0; row < m; ++row) {
            for (int64_t col = n; col < output_stride; ++col) {
                EXPECT_EQ(actual[static_cast<size_t>(1 + row * output_stride + col)], padding);
            }
        }
    }
}

TEST(CPUKernelGemmAvx2, NContigTinyMAndMaskedRemaindersMatchReference) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    constexpr int64_t k = 129;
    constexpr int64_t lhs_m_stride = k + 3;
    const std::array<int64_t, 14> columns{1, 8, 15, 16, 17, 31, 32, 33, 48, 49, 56, 57, 63, 65};
    for (const int64_t m: {1, 2, 3}) {
        for (const int64_t n: columns) {
            const int64_t output_m_stride = n + 2;
            const int64_t rhs_k_stride = n + 4;
            std::vector<float> lhs(static_cast<size_t>(m * lhs_m_stride));
            std::vector<float> rhs(static_cast<size_t>(k * rhs_k_stride));
            std::vector<float> candidate_output(
                    static_cast<size_t>(m * output_m_stride),
                    std::numeric_limits<float>::quiet_NaN());
            std::vector<float> reference_output(
                    static_cast<size_t>(m * output_m_stride),
                    std::numeric_limits<float>::quiet_NaN());
            FillValues(lhs);
            FillValues(rhs);
            for (int64_t row = 0; row < m; ++row) {
                for (int64_t col = n; col < output_m_stride; ++col) {
                    candidate_output[static_cast<size_t>(row * output_m_stride + col)] = 13.0F;
                }
            }

            const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
                    .a = reinterpret_cast<const std::byte*>(lhs.data()),
                    .b = reinterpret_cast<const std::byte*>(rhs.data()),
                    .c = reinterpret_cast<std::byte*>(candidate_output.data()),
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
            reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
            ExpectGemmNearReference(candidate_args, reference_args,
                                    &cpu::detail::RunGemmA32B32RhsNContigAvx2);
            for (int64_t row = 0; row < m; ++row) {
                for (int64_t col = n; col < output_m_stride; ++col) {
                    EXPECT_EQ(candidate_output[static_cast<size_t>(row * output_m_stride + col)],
                              13.0F);
                }
            }
        }
    }
}

TEST(CPUKernelGemmAvx2, NContigTinyMHandlesSmallKAndShortKRuns) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    constexpr int64_t m = 3;
    constexpr int64_t n = 65;
    constexpr int64_t output_m_stride = n + 2;
    constexpr int64_t rhs_k_stride = n + 3;
    for (const int64_t k: {1, 2, 3, 6, 7, 63, 64, 65}) {
        std::vector<float> lhs(static_cast<size_t>(m * k));
        std::vector<float> rhs(static_cast<size_t>(k * rhs_k_stride));
        std::vector<float> candidate_output(static_cast<size_t>(m * output_m_stride),
                                            std::numeric_limits<float>::quiet_NaN());
        std::vector<float> reference_output(static_cast<size_t>(m * output_m_stride),
                                            std::numeric_limits<float>::quiet_NaN());
        FillValues(lhs);
        FillValues(rhs);

        const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
                .a = reinterpret_cast<const std::byte*>(lhs.data()),
                .b = reinterpret_cast<const std::byte*>(rhs.data()),
                .c = reinterpret_cast<std::byte*>(candidate_output.data()),
                .m = m,
                .n = n,
                .k = k,
                .a_m_stride = k,
                .a_k_stride = 1,
                .b_k_stride = rhs_k_stride,
                .b_n_stride = 1,
                .c_m_stride = output_m_stride,
                .c_n_stride = 1,
        };
        auto reference_args = candidate_args;
        reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
        ExpectGemmNearReference(candidate_args, reference_args,
                                &cpu::detail::RunGemmA32B32RhsNContigAvx2);
    }
}

TEST(CPUKernelGemmAvx2, RoutesTinyMContigThroughSelector) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    constexpr int64_t k = 129;
    constexpr int64_t n = 65;
    for (const int64_t m: {1, 2, 3}) {
        const int64_t lhs_m_stride = k + 3;
        const int64_t output_m_stride = n + 2;
        const int64_t rhs_k_stride = n + 4;
        std::vector<float> lhs(static_cast<size_t>(m * lhs_m_stride));
        std::vector<float> rhs(static_cast<size_t>(k * rhs_k_stride));
        std::vector<float> candidate_output(static_cast<size_t>(m * output_m_stride), 5.0F);
        std::vector<float> reference_output(static_cast<size_t>(m * output_m_stride), -9.0F);
        FillValues(lhs);
        FillValues(rhs);

        const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
                .a = reinterpret_cast<const std::byte*>(lhs.data()),
                .b = reinterpret_cast<const std::byte*>(rhs.data()),
                .c = reinterpret_cast<std::byte*>(candidate_output.data()),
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
        ASSERT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(candidate_args),
                  cpu::detail::F32RhsContiguity::kNContig);
        auto reference_args = candidate_args;
        reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
        ExpectGemmNearReference(candidate_args, reference_args, &RunGemmViaSelector);
    }
}

TEST(CPUKernelGemmAvx2, NContigGateMinimumMatchesReference) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    constexpr int64_t m = 4;
    constexpr int64_t k = 128;
    constexpr int64_t n = 64;
    constexpr int64_t output_m_stride = n + 2;
    constexpr int64_t rhs_k_stride = n + 3;
    std::vector<float> lhs(static_cast<size_t>(m * k));
    std::vector<float> rhs(static_cast<size_t>(k * rhs_k_stride));
    std::vector<float> candidate_output(static_cast<size_t>(m * output_m_stride), 5.0F);
    std::vector<float> reference_output(static_cast<size_t>(m * output_m_stride), -11.0F);
    FillValues(lhs);
    FillValues(rhs);

    const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(candidate_output.data()),
            .m = m,
            .n = n,
            .k = k,
            .a_m_stride = k,
            .a_k_stride = 1,
            .b_k_stride = rhs_k_stride,
            .b_n_stride = 1,
            .c_m_stride = output_m_stride,
            .c_n_stride = 1,
    };
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
    ExpectGemmNearReference(candidate_args, reference_args,
                            &cpu::detail::RunGemmA32B32RhsNContigAvx2);
}

struct SmallMShape {
    int64_t m;
    int64_t k;
    int64_t n;
};

std::string SmallMShapeName(const testing::TestParamInfo<SmallMShape>& info) {
    return "M" + std::to_string(info.param.m) + "K" + std::to_string(info.param.k) +
           "N" + std::to_string(info.param.n);
}

class CPUKernelGemmAvx2SmallMTest : public testing::TestWithParam<SmallMShape> {};

TEST_P(CPUKernelGemmAvx2SmallMTest, MatchesDoubleReference) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    const SmallMShape test_case = GetParam();
    // Padded row strides exercise the per-row pointer arithmetic of the
    // unpacked 3/2/1-row and 4/2/1-column tile paths.
    const int64_t lhs_m_stride = test_case.k + 3;
    const int64_t output_m_stride = test_case.n + 2;
    const int64_t rhs_n_stride = test_case.k + 5;
    std::vector<float> lhs(static_cast<size_t>(test_case.m * lhs_m_stride));
    std::vector<float> rhs(static_cast<size_t>(test_case.n * rhs_n_stride));
    std::vector<float> candidate_output(static_cast<size_t>(test_case.m * output_m_stride), 17.0F);
    std::vector<float> reference_output(static_cast<size_t>(test_case.m * output_m_stride), -19.0F);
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
            .b_k_stride = 1,
            .b_n_stride = rhs_n_stride,
            .c_m_stride = output_m_stride,
            .c_n_stride = 1,
    };
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
    ExpectGemmNearReference(candidate_args, reference_args,
                            &cpu::detail::RunGemmA32B32RhsKContigAvx2);

    // Output guards stay untouched in the padding past each logical row end.
    for (int64_t row = 0; row < test_case.m; ++row) {
        EXPECT_EQ(candidate_output[static_cast<size_t>(row * output_m_stride + test_case.n)], 17.0F);
        EXPECT_EQ(candidate_output[static_cast<size_t>(row * output_m_stride + test_case.n + 1)], 17.0F);
        EXPECT_EQ(reference_output[static_cast<size_t>(row * output_m_stride + test_case.n)], -19.0F);
        EXPECT_EQ(reference_output[static_cast<size_t>(row * output_m_stride + test_case.n + 1)], -19.0F);
    }
}

INSTANTIATE_TEST_SUITE_P(
        SmallMShapes,
        CPUKernelGemmAvx2SmallMTest,
        testing::Values(
                SmallMShape{2, 8, 5},
                SmallMShape{2, 31, 31},
                SmallMShape{3, 33, 7},
                SmallMShape{4, 32, 33},
                SmallMShape{7, 33, 31},
                SmallMShape{8, 64, 9},
                SmallMShape{8, 1024, 33},
                SmallMShape{9, 128, 16},
                SmallMShape{9, 127, 17},
                SmallMShape{9, 128, 17},
                SmallMShape{9, 128, 35}),
        SmallMShapeName);

class CPUKernelGemmAvx2BlockedTest : public testing::TestWithParam<SmallMShape> {};

TEST_P(CPUKernelGemmAvx2BlockedTest, MatchesDoubleReference) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    const SmallMShape test_case = GetParam();
    // Padded strides exercise the packed-panel pointer arithmetic as well as
    // the N-tail and M-tail edge handling of the blocked path.
    const int64_t lhs_m_stride = test_case.k + 3;
    const int64_t output_m_stride = test_case.n + 2;
    const int64_t rhs_n_stride = test_case.k + 5;
    std::vector<float> lhs(static_cast<size_t>(test_case.m * lhs_m_stride));
    std::vector<float> rhs(static_cast<size_t>(test_case.n * rhs_n_stride));
    std::vector<float> candidate_output(static_cast<size_t>(test_case.m * output_m_stride), 11.0F);
    std::vector<float> reference_output(static_cast<size_t>(test_case.m * output_m_stride), -13.0F);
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
            .b_k_stride = 1,
            .b_n_stride = rhs_n_stride,
            .c_m_stride = output_m_stride,
            .c_n_stride = 1,
    };
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
    ExpectGemmNearReference(candidate_args, reference_args,
                            &cpu::detail::RunGemmA32B32RhsKContigAvx2);

    for (int64_t row = 0; row < test_case.m; ++row) {
        EXPECT_EQ(candidate_output[static_cast<size_t>(row * output_m_stride + test_case.n)], 11.0F);
        EXPECT_EQ(reference_output[static_cast<size_t>(row * output_m_stride + test_case.n)], -13.0F);
    }
}

INSTANTIATE_TEST_SUITE_P(
        BlockedShapes,
        CPUKernelGemmAvx2BlockedTest,
        testing::Values(
                SmallMShape{9, 33, 17},
                SmallMShape{13, 2049, 1025},
                // Odd M folds the final row into the blocked driver for all
                // K/N; these boundary shapes still exercise the N tail paths.
                SmallMShape{11, 2048, 1024},
                SmallMShape{11, 2047, 1024},
                SmallMShape{11, 2048, 1023},
                SmallMShape{9, 33, 9},
                SmallMShape{10, 17, 17},
                SmallMShape{11, 31, 31},
                SmallMShape{15, 513, 15},
                SmallMShape{16, 1024, 33},
                SmallMShape{17, 511, 65},
                SmallMShape{33, 4097, 17},
                SmallMShape{64, 128, 103},
                SmallMShape{64, 512, 129},
                SmallMShape{65, 4097, 33},
                SmallMShape{128, 1024, 264},
                SmallMShape{129, 256, 55},
                SmallMShape{129, 1025, 264},
                SmallMShape{512, 513, 81}),
        SmallMShapeName);

TEST(CPUKernelGemmAvx2, BlockedTilePreservesFmaOrderAcrossKPanels) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    constexpr int64_t m = 12;
    constexpr int64_t n = 16;
    constexpr int64_t panel_size = 512;
    constexpr int64_t k = panel_size + 3;
    std::vector<float> lhs(m * k);
    std::vector<float> rhs(n * k);
    std::vector<float> output(m * n, std::numeric_limits<float>::quiet_NaN());
    for (int64_t i = 0; i < m * k; ++i) {
        lhs[i] = static_cast<float>(i % 29 - 14) / 19.0F;
    }
    for (int64_t i = 0; i < n * k; ++i) {
        rhs[i] = static_cast<float>(i % 53 - 26) / 37.0F;
    }
    cpu::detail::RunGemmA32B32RhsKContigAvx2(cpu::detail::GemmArgs{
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
    });

    for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = 0; col < n; ++col) {
            float expected = 0.0F;
            for (int64_t begin = 0; begin < k; begin += panel_size) {
                float sum = 0.0F;
                for (int64_t inner = begin; inner < std::min(k, begin + panel_size); ++inner) {
                    sum = std::fma(lhs[row * k + inner], rhs[col * k + inner], sum);
                }
                expected += sum;
            }
            EXPECT_EQ(output[row * n + col], expected) << "row=" << row << " col=" << col;
        }
    }
}

TEST(CPUKernelGemmAvx2, KContigEntryHandlesGenericMAndPaddedRows) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    constexpr int64_t m = 16;
    constexpr int64_t k = 17;
    constexpr int64_t n = 4;
    std::vector<float> lhs(static_cast<size_t>(m * (k + 3)));
    std::vector<float> rhs(static_cast<size_t>(n * (k + 5)));
    std::vector<float> candidate_output(static_cast<size_t>(m * (n + 4)), 7.0F);
    std::vector<float> reference_output(static_cast<size_t>(m * (n + 4)), -11.0F);
    FillValues(lhs);
    FillValues(rhs);

    const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(candidate_output.data()),
            .m = m,
            .n = n,
            .k = k,
            .a_m_stride = k + 3,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = k + 5,
            .c_m_stride = n + 4,
            .c_n_stride = 1,
    };
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
    ExpectGemmNearReference(candidate_args, reference_args,
                            &cpu::detail::RunGemmA32B32RhsKContigAvx2);
}

TEST(CPUKernelGemmAvx2, KContigEntryOverwritesOutput) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    constexpr std::array<float, 3> lhs = {1.0F, -2.0F, 0.5F};
    constexpr std::array<float, 6> rhs = {
            2.0F,
            1.0F,
            -1.0F,
            -0.5F,
            3.0F,
            4.0F,
    };
    std::array<float, 2> output = {101.0F, -101.0F};
    cpu::detail::RunGemmA32B32RhsKContigAvx2(cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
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

void ExpectLayoutEntryMatchesReference(const cpu::detail::GemmArgs& args) {
    const size_t output_size = static_cast<size_t>(args.m * args.c_m_stride);
    std::vector<float> candidate_output(output_size,
                                        std::numeric_limits<float>::quiet_NaN());
    std::vector<float> reference_output(output_size,
                                        std::numeric_limits<float>::quiet_NaN());
    auto candidate_args = args;
    candidate_args.c = reinterpret_cast<std::byte*>(candidate_output.data());
    auto reference_args = args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
    const GemmRunner runner = args.b_k_stride == 1
                                      ? &cpu::detail::RunGemmA32B32RhsKContigAvx2
                                      : &cpu::detail::RunGemmA32B32RhsNContigAvx2;
    ExpectGemmNearReference(candidate_args, reference_args, runner);
}

TEST(CPUKernelGemmAvx2, KContigRemainderTilesMatchReference) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    for (const int64_t k: {7, 8, 9, 15, 16, 17, 31, 32, 33, 39, 40, 41, 129}) {
        const int64_t lhs_stride = k + 3;
        const int64_t rhs_stride = k + 5;
        for (const int64_t m: {1, 2, 3}) {
            std::vector<float> lhs(static_cast<size_t>((m - 1) * lhs_stride + k));
            FillValues(lhs);
            for (const int64_t n: {1, 2, 3, 4, 5, 6, 7}) {
                std::vector<float> rhs(static_cast<size_t>((n - 1) * rhs_stride + k));
                FillValues(rhs);
                ExpectLayoutEntryMatchesReference(cpu::detail::GemmArgs{
                        .a = reinterpret_cast<const std::byte*>(lhs.data()),
                        .b = reinterpret_cast<const std::byte*>(rhs.data()),
                        .c = nullptr,
                        .m = m,
                        .n = n,
                        .k = k,
                        .a_m_stride = lhs_stride,
                        .a_k_stride = 1,
                        .b_k_stride = 1,
                        .b_n_stride = rhs_stride,
                        .c_m_stride = n + 2,
                        .c_n_stride = 1,
                });
            }
        }
    }
}

TEST(CPUKernelGemmAvx2, KContigEntryMatchesReference) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    for (const int64_t m: {8, 9, 10}) {
        for (const int64_t n: {15, 16, 17}) {
            for (const int64_t k: {127, 128, 511, 512, 513}) {
                std::vector<float> lhs(static_cast<size_t>(m * k));
                std::vector<float> rhs(static_cast<size_t>(n * k));
                FillValues(lhs);
                FillValues(rhs);
                ExpectLayoutEntryMatchesReference(cpu::detail::GemmArgs{
                        .a = reinterpret_cast<const std::byte*>(lhs.data()),
                        .b = reinterpret_cast<const std::byte*>(rhs.data()),
                        .c = nullptr,
                        .m = m,
                        .n = n,
                        .k = k,
                        .a_m_stride = k,
                        .a_k_stride = 1,
                        .b_k_stride = 1,
                        .b_n_stride = k,
                        .c_m_stride = n,
                        .c_n_stride = 1,
                });
            }
        }
    }
}

TEST(CPUKernelGemmAvx2, NContigEntryMatchesReference) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    for (const int64_t m: {1, 2, 3, 4, 5, 6, 9, 13}) {
        for (const int64_t n: {64, 65, 71, 72, 73, 79}) {
            for (const int64_t k: {128, 129}) {
                std::vector<float> lhs(static_cast<size_t>(m * k));
                std::vector<float> rhs(static_cast<size_t>(k * n));
                FillValues(lhs);
                FillValues(rhs);
                ExpectLayoutEntryMatchesReference(cpu::detail::GemmArgs{
                        .a = reinterpret_cast<const std::byte*>(lhs.data()),
                        .b = reinterpret_cast<const std::byte*>(rhs.data()),
                        .c = nullptr,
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
            }
        }
    }
}

TEST(CPUKernelGemmAvx2Blocked, OverwritesNanPrefilledOutput) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    constexpr int64_t m = 10;
    constexpr int64_t k = 512;
    constexpr int64_t n = 17;
    std::vector<float> lhs(static_cast<size_t>(m * k));
    std::vector<float> rhs(static_cast<size_t>(n * k));
    std::vector<float> candidate_output(static_cast<size_t>(m * n),
                                        std::numeric_limits<float>::quiet_NaN());
    std::vector<float> reference_output(static_cast<size_t>(m * n),
                                        std::numeric_limits<float>::quiet_NaN());
    FillValues(lhs);
    FillValues(rhs);

    const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(candidate_output.data()),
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
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
    ExpectGemmNearReference(candidate_args, reference_args, &RunGemmViaSelector);
    for (const float value: candidate_output) {
        EXPECT_TRUE(std::isfinite(value));
    }
}

TEST(CPUKernelGemmAvx2Blocked, CancelsAcrossKPanelsInAscendingOrder) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    // Alternating +1/-1 products over an even K: ascending accumulation keeps
    // every partial sum in {-1, 0, +1} exactly, so the result must be exactly
    // +0.0 across K panels. M >= 9 and N = NR keep the production entry fully
    // on the blocked path (12 rows decompose to two 6-row tiles).
    constexpr int64_t m = 12;
    constexpr int64_t k = 1024;
    constexpr int64_t n = 16;
    std::vector<float> lhs(static_cast<size_t>(m * k));
    std::vector<float> rhs(static_cast<size_t>(n * k), 1.0F);
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t index = 0; index < k; ++index) {
            lhs[static_cast<size_t>(row * k + index)] = (index % 2 == 0) ? 1.0F : -1.0F;
        }
    }

    std::vector<float> output(static_cast<size_t>(m * n), -7.0F);
    const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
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
    RunGemmViaSelector(candidate_args);
    for (const float value: output) {
        EXPECT_EQ(value, 0.0F);
        EXPECT_FALSE(std::signbit(value));
    }
}

TEST(CPUKernelGemmAvx2, RoutesSmallMAndNContigShapesThroughSelector) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    // The production entry uses the unpacked small-M tiles here.
    constexpr int64_t small_m = 3;
    constexpr int64_t k = 257;
    constexpr int64_t n = 129;
    std::vector<float> lhs(static_cast<size_t>(small_m * k));
    std::vector<float> rhs(static_cast<size_t>(n * k));
    std::vector<float> candidate_output(static_cast<size_t>(small_m * n), 7.0F);
    std::vector<float> reference_output(static_cast<size_t>(small_m * n), -11.0F);
    FillValues(lhs);
    FillValues(rhs);

    const cpu::detail::GemmArgs small_m_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(candidate_output.data()),
            .m = small_m,
            .n = n,
            .k = k,
            .a_m_stride = k,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = k,
            .c_m_stride = n,
            .c_n_stride = 1,
    };
    auto small_m_reference_args = small_m_args;
    small_m_reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
    ExpectGemmNearReference(small_m_args, small_m_reference_args, &RunGemmViaSelector);

    // The production entry selects the N-contiguous SIMD path here.
    constexpr int64_t m = 16;
    constexpr int64_t rhs_k_stride = n + 4;
    std::vector<float> strided_lhs(static_cast<size_t>(m * (k + 3)));
    std::vector<float> strided_rhs(static_cast<size_t>(k * rhs_k_stride));
    std::vector<float> strided_candidate(static_cast<size_t>(m * (n + 4)), 5.0F);
    std::vector<float> strided_reference(static_cast<size_t>(m * (n + 4)), -9.0F);
    FillValues(strided_lhs);
    FillValues(strided_rhs);

    const cpu::detail::GemmArgs strided_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(strided_lhs.data()),
            .b = reinterpret_cast<const std::byte*>(strided_rhs.data()),
            .c = reinterpret_cast<std::byte*>(strided_candidate.data()),
            .m = m,
            .n = n,
            .k = k,
            .a_m_stride = k + 3,
            .a_k_stride = 1,
            .b_k_stride = rhs_k_stride,
            .b_n_stride = 1,
            .c_m_stride = n + 4,
            .c_n_stride = 1,
    };
    auto strided_reference_args = strided_args;
    strided_reference_args.c = reinterpret_cast<std::byte*>(strided_reference.data());
    ExpectGemmNearReference(strided_args, strided_reference_args, &RunGemmViaSelector);
}

TEST(CPUKernelGemmAvx2, PanelizedKContigTailMatchesReference) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    constexpr int64_t m = 10;
    constexpr int64_t k = 16384;
    constexpr int64_t n = 31;
    std::vector<float> lhs(static_cast<size_t>(m * k));
    std::vector<float> rhs(static_cast<size_t>(n * k));
    std::vector<float> candidate_output(static_cast<size_t>(m * n), 7.0F);
    std::vector<float> reference_output(static_cast<size_t>(m * n), -11.0F);
    FillValues(lhs);
    FillValues(rhs);

    const cpu::detail::GemmArgs candidate_args = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(candidate_output.data()),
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
    auto reference_args = candidate_args;
    reference_args.c = reinterpret_cast<std::byte*>(reference_output.data());
    ExpectGemmNearReference(candidate_args, reference_args, &RunGemmViaSelector);
}

TEST(CPUKernelGemmAvx2, PreservesZeroDimensionAndOverwriteSemantics) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM kernel is unavailable on this host";
    }

    std::array<float, 8> zero_output{};
    zero_output.fill(-7.0F);
    RunGemmViaSelector(cpu::detail::GemmArgs{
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

    RunGemmViaSelector(cpu::detail::GemmArgs{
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
    constexpr int64_t k = 16;
    const std::array<float, 9 * k> lhs{};
    const cpu::detail::GemmArgs empty_output = cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = nullptr,
            .c = nullptr,
            .m = 9,
            .n = 0,
            .k = k,
            .a_m_stride = k,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = k,
            .c_m_stride = 3,
            .c_n_stride = 1,
    };
    RunGemmViaSelector(empty_output);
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
    FillValues(lhs);
    FillValues(weights);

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

TEST(CPUKernelGemmPackedB, ScanSupportsUnalignedOutputSliceKPanelsAndNtail) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }
    ExpectPackedDriverMatchesReference(1, 30, 513, 37, 3, &cpu::detail::RunGemmA32B32PackedBScan);
}

TEST(CPUKernelGemmPackedB, ReferenceEntryMatchesUnpackedReference) {
    ExpectPackedDriverMatchesReference(9, 16, 513, 32, 16, &cpu::detail::RunGemmA32B32PackedBReference);
}

TEST(CPUKernelGemmPackedB, BlockedHandlesMAndNTailsWithoutOverwritingEdges) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }
    ExpectPackedDriverMatchesReference(11, 19, 33, 35, 16, &cpu::detail::RunGemmA32B32PackedB);
}

TEST(CPUKernelGemmPackedB, SelectsScanWhenLargeMHasNoFullColumnTile) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }
    ExpectPackedDriverMatchesReference(9, 15, 513, 31, 16, &cpu::detail::RunGemmA32B32PackedB);
}

TEST(CPUKernelGemmPackedB, ZeroKWritesPositiveZeroToStridedOutput) {
    if (!CanExecuteAvx2Fma()) {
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

TEST(CPUKernelGemmPackedB, ValidatesMetadataEvenWithEmptyOutput) {
    if (!CanExecuteAvx2Fma()) {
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

TEST(CPUKernelGemmPackedB, RejectsInconsistentArtifactMetadata) {
    if (!CanExecuteAvx2Fma()) {
        GTEST_SKIP() << "AVX2+FMA GEMM candidate is unavailable on this host";
    }

    constexpr int64_t n = 33;
    constexpr int64_t k = 129;
    std::vector<float> lhs(static_cast<size_t>(k));
    std::vector<float> weights(static_cast<size_t>(n * k));
    std::vector<float> output(static_cast<size_t>(n), 3.0F);
    FillValues(lhs);
    FillValues(weights);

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

class CPUKernelGemmPackedBBlockedBoundaries : public testing::TestWithParam<PackedBlockedShape> {};

TEST_P(CPUKernelGemmPackedBBlockedBoundaries, MatchesReferenceAcrossTileAndBlockEdges) {
    if (!CanExecuteAvx2Fma()) {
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
        BlockedTileEdges, CPUKernelGemmPackedBBlockedBoundaries,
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

TEST(CPUKernelGemmPackedB, RegisteredLinearCandidateAcceptsZeroRows) {
    if (!CanExecuteAvx2Fma()) {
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

TEST(CPUKernelGemmPackedB, RegisteredCandidateDescriptorPacksAndExecutes) {
    if (!CanExecuteAvx2Fma()) {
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
    FillValues(input);
    FillValues(weights);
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

cpu::detail::GemmArgs MakePlanArgs(int64_t m, int64_t n, int64_t k,
                                   int64_t rhs_k_stride, int64_t rhs_n_stride) {
    return cpu::detail::GemmArgs{
            .a = nullptr,
            .b = nullptr,
            .c = nullptr,
            .m = m,
            .n = n,
            .k = k,
            .a_m_stride = k,
            .a_k_stride = 1,
            .b_k_stride = rhs_k_stride,
            .b_n_stride = rhs_n_stride,
            .c_m_stride = n,
            .c_n_stride = 1,
    };
}

TEST(CPUKernelGemmPolicy, RejectsZeroDimensionsAndNonUnitStrides) {
    using cpu::detail::F32RhsContiguity;
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(0, 8, 8, 1, 1)),
              F32RhsContiguity::kUnsupported);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(1, 0, 8, 1, 1)),
              F32RhsContiguity::kUnsupported);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(1, 8, 0, 1, 1)),
              F32RhsContiguity::kUnsupported);

    cpu::detail::GemmArgs args = MakePlanArgs(4, 64, 128, 1, 1);
    args.a_k_stride = 2;
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(args), F32RhsContiguity::kUnsupported);

    args = MakePlanArgs(4, 64, 128, 1, 1);
    args.c_n_stride = 2;
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(args), F32RhsContiguity::kUnsupported);
}

TEST(CPUKernelGemmPolicy, SelectsRawRowsFullNForNarrowColumns) {
    using cpu::detail::F32KContigStrategy;
    using cpu::detail::F32RhsContiguity;
    const cpu::detail::GemmArgs args = MakePlanArgs(9, 15, 128, 1, 1);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(args), F32RhsContiguity::kKContig);
    const cpu::detail::F32KContigPlan plan = cpu::detail::PlanF32KContigAvx2(args);
    EXPECT_EQ(plan.strategy, F32KContigStrategy::kRawRowsFullN);
    EXPECT_EQ(plan.n_full, 15);
}

TEST(CPUKernelGemmPolicy, SelectsRawRowsBlockedNForSmallM) {
    using cpu::detail::F32KContigStrategy;
    const cpu::detail::F32KContigPlan boundary =
            cpu::detail::PlanF32KContigAvx2(MakePlanArgs(3, 17, 128, 1, 1));
    EXPECT_EQ(boundary.strategy, F32KContigStrategy::kRawRowsBlockedN);
    const cpu::detail::F32KContigPlan upper =
            cpu::detail::PlanF32KContigAvx2(MakePlanArgs(9, 17, 128, 1, 1));
    EXPECT_EQ(upper.strategy, F32KContigStrategy::kRawRowsBlockedN);
}

TEST(CPUKernelGemmPolicy, SelectsNineRowStrategyAtColumnTileBoundary) {
    using cpu::detail::F32KContigStrategy;
    using cpu::detail::F32RhsContiguity;
    const cpu::detail::GemmArgs tile_args = MakePlanArgs(9, 16, 128, 1, 128);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(tile_args), F32RhsContiguity::kKContig);
    const cpu::detail::F32KContigPlan tile = cpu::detail::PlanF32KContigAvx2(tile_args);
    EXPECT_EQ(tile.strategy, F32KContigStrategy::kPackBMicroPanel);
    EXPECT_EQ(tile.n_full, 16);

    const cpu::detail::GemmArgs above_args = MakePlanArgs(9, 17, 128, 1, 128);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(above_args), F32RhsContiguity::kKContig);
    const cpu::detail::F32KContigPlan above = cpu::detail::PlanF32KContigAvx2(above_args);
    EXPECT_EQ(above.strategy, F32KContigStrategy::kRawRowsBlockedN);
    EXPECT_EQ(above.n_full, 17);
}

TEST(CPUKernelGemmPolicy, KeepsRawRowsFullNForShortKOrTinyM) {
    using cpu::detail::F32KContigStrategy;
    const cpu::detail::F32KContigPlan short_k =
            cpu::detail::PlanF32KContigAvx2(MakePlanArgs(8, 17, 127, 1, 1));
    EXPECT_EQ(short_k.strategy, F32KContigStrategy::kRawRowsFullN);
    const cpu::detail::F32KContigPlan tiny_m =
            cpu::detail::PlanF32KContigAvx2(MakePlanArgs(2, 17, 128, 1, 1));
    EXPECT_EQ(tiny_m.strategy, F32KContigStrategy::kRawRowsFullN);
}

TEST(CPUKernelGemmPolicy, SelectsPackBMicroPanelAboveSmallM) {
    using cpu::detail::F32KContigStrategy;
    const cpu::detail::F32KContigPlan even =
            cpu::detail::PlanF32KContigAvx2(MakePlanArgs(10, 64, 1024, 1, 1));
    EXPECT_EQ(even.strategy, F32KContigStrategy::kPackBMicroPanel);
    EXPECT_EQ(even.n_full, 64);

    const cpu::detail::F32KContigPlan odd =
            cpu::detail::PlanF32KContigAvx2(MakePlanArgs(11, 64, 1024, 1, 1));
    EXPECT_EQ(odd.strategy, F32KContigStrategy::kPackBMicroPanel);
    EXPECT_EQ(odd.n_full, 64);
}

TEST(CPUKernelGemmPolicy, AlignsBlockedRectangleToColumnTiles) {
    using cpu::detail::F32KContigStrategy;
    const cpu::detail::F32KContigPlan plan =
            cpu::detail::PlanF32KContigAvx2(MakePlanArgs(11, 1025, 2047, 1, 1));
    EXPECT_EQ(plan.strategy, F32KContigStrategy::kPackBMicroPanel);
    EXPECT_EQ(plan.n_full, 1024);
}

TEST(CPUKernelGemmPolicy, SelectsPackBMicroPanelForOddMWithSmallK) {
    using cpu::detail::F32KContigStrategy;
    const cpu::detail::F32KContigPlan plan =
            cpu::detail::PlanF32KContigAvx2(MakePlanArgs(11, 1024, 64, 1, 1));
    EXPECT_EQ(plan.strategy, F32KContigStrategy::kPackBMicroPanel);
    EXPECT_EQ(plan.n_full, 1024);
}

TEST(CPUKernelGemmPolicy, SelectsPackBMacroPanelForLargeM) {
    using cpu::detail::F32KContigStrategy;
    const cpu::detail::F32KContigPlan below =
            cpu::detail::PlanF32KContigAvx2(MakePlanArgs(511, 2047, 1025, 1, 1));
    EXPECT_EQ(below.strategy, F32KContigStrategy::kPackBMicroPanel);
    EXPECT_EQ(below.n_full, 2032);

    const cpu::detail::F32KContigPlan at_threshold =
            cpu::detail::PlanF32KContigAvx2(MakePlanArgs(512, 2047, 1025, 1, 1));
    EXPECT_EQ(at_threshold.strategy, F32KContigStrategy::kPackBMacroPanel);
    EXPECT_EQ(at_threshold.n_full, 2032);

    const cpu::detail::F32KContigPlan above =
            cpu::detail::PlanF32KContigAvx2(MakePlanArgs(1024, 65, 1025, 1, 1));
    EXPECT_EQ(above.strategy, F32KContigStrategy::kPackBMacroPanel);
    EXPECT_EQ(above.n_full, 64);
}

TEST(CPUKernelGemmPolicy, PanelizesKContigTailAboveWorkingSetBudget) {
    EXPECT_FALSE(cpu::detail::ShouldPanelizeF32KContigTail(0, 24576));
    EXPECT_FALSE(cpu::detail::ShouldPanelizeF32KContigTail(16, 24576));
    EXPECT_FALSE(cpu::detail::ShouldPanelizeF32KContigTail(1, 196608));
    EXPECT_TRUE(cpu::detail::ShouldPanelizeF32KContigTail(1, 196609));
    EXPECT_FALSE(cpu::detail::ShouldPanelizeF32KContigTail(15, 13107));
    EXPECT_TRUE(cpu::detail::ShouldPanelizeF32KContigTail(15, 13108));
    EXPECT_FALSE(cpu::detail::ShouldPanelizeF32KContigTail(15, 11008));
    EXPECT_TRUE(cpu::detail::ShouldPanelizeF32KContigTail(15, 16384));
}

TEST(CPUKernelGemmPolicy, PlansNContigStrategiesByShape) {
    using cpu::detail::F32NContigStrategy;
    using cpu::detail::F32RhsContiguity;

    const cpu::detail::GemmArgs small = MakePlanArgs(1, 65, 129, 7, 1);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(small), F32RhsContiguity::kNContig);
    const auto small_plan = cpu::detail::PlanF32NContigAvx2(small);
    EXPECT_EQ(small_plan.strategy, F32NContigStrategy::kTinyM);
    EXPECT_EQ(small_plan.n_full, 64);

    const auto two_row_plan =
            cpu::detail::PlanF32NContigAvx2(MakePlanArgs(2, 33, 65, 4, 1));
    EXPECT_EQ(two_row_plan.strategy, F32NContigStrategy::kTinyM);
    EXPECT_EQ(two_row_plan.n_full, 32);

    const auto blocked_plan =
            cpu::detail::PlanF32NContigAvx2(MakePlanArgs(4, 65, 129, 7, 1));
    EXPECT_EQ(blocked_plan.strategy, F32NContigStrategy::kBlockedPanel);
    EXPECT_EQ(blocked_plan.n_full, 64);

    const auto narrow_wide =
            cpu::detail::PlanF32NContigAvx2(MakePlanArgs(3, 31, 128, 5, 1));
    EXPECT_EQ(narrow_wide.strategy, F32NContigStrategy::kTinyM);
    EXPECT_EQ(narrow_wide.n_full, 0);

    const auto masked_only =
            cpu::detail::PlanF32NContigAvx2(MakePlanArgs(3, 15, 128, 5, 1));
    EXPECT_EQ(masked_only.strategy, F32NContigStrategy::kMaskedTailOnly);
    EXPECT_EQ(masked_only.n_full, 0);

    const auto blocked_narrow =
            cpu::detail::PlanF32NContigAvx2(MakePlanArgs(4, 31, 128, 5, 1));
    EXPECT_EQ(blocked_narrow.strategy, F32NContigStrategy::kBlockedPanel);
    EXPECT_EQ(blocked_narrow.n_full, 16);
}

TEST(CPUKernelGemmPolicy, LimitsNContigBPackingToLargeStridedShapes) {
    const auto plan = cpu::detail::PlanF32NContigAvx2(MakePlanArgs(8, 3072, 2048, 3072, 1));
    EXPECT_EQ(plan.strategy, cpu::detail::F32NContigStrategy::kBlockedPanel);
    EXPECT_TRUE(cpu::detail::ShouldPackB(MakePlanArgs(8, 3072, 2048, 3072, 1)));
    EXPECT_TRUE(cpu::detail::ShouldPackB(MakePlanArgs(97, 3089, 2049, 3328, 1)));
    EXPECT_FALSE(cpu::detail::ShouldPackB(MakePlanArgs(7, 3072, 2048, 3072, 1)));
    EXPECT_FALSE(cpu::detail::ShouldPackB(MakePlanArgs(8, 3071, 2048, 3072, 1)));
    EXPECT_FALSE(cpu::detail::ShouldPackB(MakePlanArgs(8, 3072, 2047, 3072, 1)));
    EXPECT_FALSE(cpu::detail::ShouldPackB(MakePlanArgs(8, 3072, 2048, 3073, 1)));
    EXPECT_FALSE(cpu::detail::ShouldPackB(MakePlanArgs(8, 3072, 2048, 0, 1)));
    EXPECT_FALSE(cpu::detail::ShouldPackB(MakePlanArgs(8, 3072, 2048, 2560, 1)));
}

TEST(CPUKernelGemmPolicy, SelectsNContigForProfitableTinyMShapes) {
    using cpu::detail::F32RhsContiguity;
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(3, 64, 128, 7, 1)),
              F32RhsContiguity::kNContig);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(4, 63, 128, 7, 1)),
              F32RhsContiguity::kNContig);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(4, 64, 127, 7, 1)),
              F32RhsContiguity::kNContig);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(1, 64, 8, 2, 1)),
              F32RhsContiguity::kNContig);
}

TEST(CPUKernelGemmPolicy, RejectsNContigBelowVectorAndRowGates) {
    using cpu::detail::F32RhsContiguity;
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(1, 63, 128, 7, 1)),
              F32RhsContiguity::kUnsupported);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(1, 64, 7, 7, 1)),
              F32RhsContiguity::kUnsupported);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(2, 7, 128, 7, 1)),
              F32RhsContiguity::kUnsupported);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(2, 8, 7, 7, 1)),
              F32RhsContiguity::kUnsupported);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(4, 15, 128, 7, 1)),
              F32RhsContiguity::kNContig);
}

TEST(CPUKernelGemmPolicy, RoutesTallNarrowNContigToMaskedTail) {
    using cpu::detail::F32RhsContiguity;
    for (int64_t n = 1; n < 8; ++n) {
        const auto args = MakePlanArgs(128, n, 32, n + 1, 1);
        EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(args), F32RhsContiguity::kNContig);
        EXPECT_EQ(cpu::detail::PlanF32NContigAvx2(args).strategy, cpu::detail::F32NContigStrategy::kMaskedTailOnly);
    }
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(128, 5, 8, 5, 1)), F32RhsContiguity::kNContig);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(127, 5, 8, 5, 1)), F32RhsContiguity::kUnsupported);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(128, 5, 7, 5, 1)), F32RhsContiguity::kUnsupported);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(128, 1, 8, 1, 1)), F32RhsContiguity::kKContig);
}

TEST(CPUKernelGemmPolicy, RetainsScalarFourColumnTileForShortReductions) {
    using cpu::detail::F32RhsContiguity;
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(128, 4, 31, 4, 1)), F32RhsContiguity::kUnsupported);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(128, 4, 32, 4, 1)), F32RhsContiguity::kNContig);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(511, 4, 8, 4, 1)), F32RhsContiguity::kUnsupported);
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(512, 4, 8, 4, 1)), F32RhsContiguity::kNContig);
}

TEST(CPUKernelGemmPolicy, PrefersKContigWhenBothStridesAreUnit) {
    EXPECT_EQ(cpu::detail::SelectF32RhsContiguityAvx2(MakePlanArgs(4, 64, 128, 1, 1)),
              cpu::detail::F32RhsContiguity::kKContig);
}

TEST(CPUKernelGemmPolicy, SelectsPackedBConsumerAtNineRows) {
    using cpu::detail::PackedBStrategy;
    using cpu::detail::PackedGemmF32Args;
    PackedGemmF32Args packed{
            .gemm = MakePlanArgs(8, 16, 128, 0, 0),
            .logical_n = 32,
            .logical_k = 128,
            .weight_n_offset = 16,
            .n_blocks = 2,
    };
    EXPECT_EQ(cpu::detail::PlanPackedB(packed), PackedBStrategy::kScan);
    packed.gemm.m = 9;
    EXPECT_EQ(cpu::detail::PlanPackedB(packed), PackedBStrategy::kBlocked);
    packed.gemm.n = 15;
    EXPECT_EQ(cpu::detail::PlanPackedB(packed), PackedBStrategy::kScan);
}

TEST(CPUKernelGemmPolicy, PackedBScanHandlesUnalignedSlicesAndInputKStride) {
    using cpu::detail::PackedBStrategy;
    cpu::detail::PackedGemmF32Args packed{
            .gemm = MakePlanArgs(9, 16, 128, 0, 0),
            .logical_n = 32,
            .logical_k = 128,
            .weight_n_offset = 15,
            .n_blocks = 2,
    };
    EXPECT_EQ(cpu::detail::PlanPackedB(packed), PackedBStrategy::kScan);
    packed.weight_n_offset = 16;
    packed.gemm.a_k_stride = 2;
    EXPECT_EQ(cpu::detail::PlanPackedB(packed), PackedBStrategy::kScan);
}

TEST(CPUKernelGemmPolicy, PackedBReferenceHandlesStridedOutputAndZeroK) {
    using cpu::detail::PackedBStrategy;
    cpu::detail::PackedGemmF32Args packed{
            .gemm = MakePlanArgs(9, 16, 128, 0, 0),
            .logical_n = 16,
            .logical_k = 128,
            .n_blocks = 1,
    };
    packed.gemm.c_n_stride = 2;
    EXPECT_EQ(cpu::detail::PlanPackedB(packed), PackedBStrategy::kReference);
    packed.gemm.c_n_stride = 1;
    packed.gemm.k = 0;
    packed.logical_k = 0;
    EXPECT_EQ(cpu::detail::PlanPackedB(packed), PackedBStrategy::kReference);
}

} // namespace
