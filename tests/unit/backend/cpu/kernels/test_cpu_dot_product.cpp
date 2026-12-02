#include "aethermind/backend/cpu/cpu_info.h"
#include "backend/cpu/kernels/dot_product/dot_product.h"
#include "backend/cpu/kernels/dot_product/dot_product_internal.h"

#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <iterator>
#include <vector>

namespace {

using aethermind::cpu::DetectCpuCapabilities;
using aethermind::cpu::DotProductF32;
using aethermind::cpu::detail::DotProductF32MultiTargetScalar;
using aethermind::cpu::detail::DotProductF32Scalar;
#if defined(DOT_PRODUCT_HAS_AVX2_FMA_KERNEL)
using aethermind::cpu::detail::DotProductF32Avx2;
using aethermind::cpu::detail::DotProductF32MultiTargetAvx2;
#endif

std::vector<float> MakeValues(std::size_t n) {
    std::vector<float> values(n);
    for (std::size_t i = 0; i < n; ++i) {
        values[i] = static_cast<float>(static_cast<int>(i * 17U + 5U) % 101 - 50) * 0.125F;
    }
    return values;
}

double ReferenceDotProductF64(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return sum;
}

void ExpectNearGolden(const std::vector<float>& a, const std::vector<float>& b, float actual) {
    const double golden = ReferenceDotProductF64(a, b);
    const double tolerance = 1.0e-4 * std::abs(golden) + 1.0e-4;
    EXPECT_NEAR(static_cast<double>(actual), golden, tolerance);
}

TEST(CPUKernelDotProduct, MatchesDoubleGoldenAcrossBlockBoundaries) {
    const std::size_t sizes[] = {0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024, 65536};
    for (const std::size_t n: sizes) {
        SCOPED_TRACE("n=" + std::to_string(n));
        const std::vector<float> a = MakeValues(n);
        const std::vector<float> b = MakeValues(n);
        const float actual = DotProductF32(a.data(), b.data(), n);
        ExpectNearGolden(a, b, actual);
    }
}

TEST(CPUKernelDotProduct, ZeroLengthReturnsPlusZero) {
    const float actual = DotProductF32(static_cast<const float*>(nullptr),
                                       static_cast<const float*>(nullptr), 0);
    EXPECT_EQ(actual, +0.0F);
}

TEST(CPUKernelDotProduct, StridedInputsMatchDoubleGolden) {
    const std::size_t sizes[] = {1, 3, 4, 5, 6, 7, 65};
    const std::size_t strides[][2] = {{2, 1}, {1, 3}, {2, 3}};
    for (const std::size_t n: sizes) {
        const std::vector<float> lhs = MakeValues(n);
        std::vector<float> rhs = MakeValues(n);
        for (float& value: rhs) {
            value *= 0.1f;
        }
        for (const auto& [lhs_stride, rhs_stride]: strides) {
            SCOPED_TRACE(testing::Message() << "n=" << n << " lhs stride=" << lhs_stride << " rhs stride=" << rhs_stride);
            std::vector<float> strided_lhs((n - 1) * lhs_stride + 1, 100.0f);
            std::vector<float> strided_rhs((n - 1) * rhs_stride + 1, 100.0f);
            for (std::size_t k = 0; k < n; ++k) {
                strided_lhs[k * lhs_stride] = lhs[k];
                strided_rhs[k * rhs_stride] = rhs[k];
            }
            const float actual = DotProductF32(strided_lhs.data(), strided_rhs.data(), n, lhs_stride, rhs_stride);
            ExpectNearGolden(lhs, rhs, actual);
            EXPECT_EQ(actual, DotProductF32Scalar(lhs.data(), rhs.data(), n));
        }
    }
}

TEST(CPUKernelDotProduct, StridedZeroLengthReturnsPlusZero) {
    const float actual = DotProductF32(nullptr, nullptr, 0, 2, 3);
    EXPECT_EQ(actual, 0.0f);
    EXPECT_FALSE(std::signbit(actual));
}

TEST(CPUKernelDotProduct, HandlesUnalignedPointers) {
    constexpr std::size_t kSize = 1000;
    std::vector<float> a_storage(kSize + 8);
    std::vector<float> b_storage(kSize + 8);
    for (std::size_t i = 0; i < kSize + 8; ++i) {
        a_storage[i] = static_cast<float>(static_cast<int>(i * 3U + 1U) % 97 - 48) * 0.25F;
        b_storage[i] = static_cast<float>(static_cast<int>(i * 11U + 7U) % 89 - 44) * 0.125F;
    }
    for (std::size_t offset = 0; offset <= 3; ++offset) {
        SCOPED_TRACE("offset=" + std::to_string(offset));
        std::vector<float> a(a_storage.begin() + static_cast<std::ptrdiff_t>(offset),
                             a_storage.begin() + static_cast<std::ptrdiff_t>(offset + kSize));
        std::vector<float> b(b_storage.begin() + static_cast<std::ptrdiff_t>(offset),
                             b_storage.begin() + static_cast<std::ptrdiff_t>(offset + kSize));
        const float actual = DotProductF32(a.data(), b.data(), kSize);
        ExpectNearGolden(a, b, actual);
    }
}

TEST(CPUKernelDotProduct, ScalarCoreMatchesGolden) {
    constexpr std::size_t kSize = 1000;
    const std::vector<float> a = MakeValues(kSize);
    const std::vector<float> b = MakeValues(kSize);
    const float actual = DotProductF32Scalar(a.data(), b.data(), kSize);
    ExpectNearGolden(a, b, actual);
}

TEST(CPUKernelDotProduct, ScalarCoreMatchesGoldenAcrossTailLengths) {
    alignas(16) constexpr float a[] = {0, 2, -3, 5, -7, 11, -13, 17, -19, 23, -29, 31};
    alignas(16) constexpr float b[] = {0, 3, 2, -1, 4, 2, -3, -2, 1, -1, -2, 1};
    double golden = 0.0;
    for (std::size_t n = 1; n < std::size(a); ++n) {
        SCOPED_TRACE(n);
        golden += static_cast<double>(a[n]) * b[n];
        EXPECT_EQ(DotProductF32Scalar(a + 1, b + 1, n), golden);
    }
}

#if defined(DOT_PRODUCT_HAS_AVX2_FMA_KERNEL)
TEST(CPUKernelDotProduct, Avx2CoreMatchesGolden) {
    constexpr std::size_t kSize = 1000;
    const std::vector<float> a = MakeValues(kSize);
    const std::vector<float> b = MakeValues(kSize);
    const float actual = DotProductF32Avx2(a.data(), b.data(), kSize);
    ExpectNearGolden(a, b, actual);
}
#endif

TEST(CPUKernelDotProduct, DispatchMatchesSelectedCore) {
    constexpr std::size_t kSize = 100;
    const std::vector<float> a = MakeValues(kSize);
    const std::vector<float> b = MakeValues(kSize);
    const auto capabilities = DetectCpuCapabilities();
    ASSERT_TRUE(capabilities.ok());
    EXPECT_EQ(DotProductF32(a.data(), b.data(), kSize, 1, 1),
              DotProductF32(a.data(), b.data(), kSize));
#if defined(DOT_PRODUCT_HAS_AVX2_FMA_KERNEL)
    const bool expect_avx2 = capabilities->effective_features.Contains(aethermind::CpuFeature::kAvx2) &&
                             capabilities->effective_features.Contains(aethermind::CpuFeature::kFma);
    if (expect_avx2) {
        EXPECT_EQ(DotProductF32(a.data(), b.data(), kSize),
                  DotProductF32Avx2(a.data(), b.data(), kSize));
    } else {
        EXPECT_EQ(DotProductF32(a.data(), b.data(), kSize),
                  DotProductF32Scalar(a.data(), b.data(), kSize));
    }
#else
    EXPECT_EQ(DotProductF32(a.data(), b.data(), kSize),
              DotProductF32Scalar(a.data(), b.data(), kSize));
#endif
}

// Multi-target: out[t] = sum_k lhs[k] * rhs[t * rhs_stride + k].
namespace {

std::vector<float> MakeMatrix(std::size_t num_targets, std::size_t stride, std::size_t n) {
    std::vector<float> matrix(num_targets * stride + n);
    for (std::size_t t = 0; t < num_targets; ++t) {
        for (std::size_t k = 0; k < n; ++k) {
            matrix[t * stride + k] = static_cast<float>(static_cast<int>((t + 1U) * 19U + k * 7U) % 89 - 44) * 0.25F;
        }
    }
    return matrix;
}

void ExpectMultiNearGolden(const std::vector<float>& lhs, const std::vector<float>& rhs,
                           std::size_t n, std::size_t num_targets, std::size_t rhs_stride,
                           const std::vector<float>& actual,
                           std::size_t lhs_k_stride = 1, std::size_t rhs_k_stride = 1) {
    ASSERT_EQ(actual.size(), num_targets);
    for (std::size_t t = 0; t < num_targets; ++t) {
        double golden = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            golden += static_cast<double>(lhs[k * lhs_k_stride]) *
                      static_cast<double>(rhs[t * rhs_stride + k * rhs_k_stride]);
        }
        const double tolerance = 1.0e-4 * std::abs(golden) + 1.0e-4;
        EXPECT_NEAR(static_cast<double>(actual[t]), golden, tolerance) << "t=" << t;
    }
}

void ExpectMultiDispatchMatchesCore(const std::vector<float>& lhs, const std::vector<float>& rhs,
                                    std::size_t n, std::size_t num_targets, std::size_t rhs_stride) {
    const auto capabilities = DetectCpuCapabilities();
    ASSERT_TRUE(capabilities.ok());
    std::vector<float> dispatched(num_targets);
    aethermind::cpu::DotProductF32MultiTarget(lhs.data(), rhs.data(), n, num_targets,
                                              rhs_stride, dispatched.data());
    std::vector<float> explicit_unit(num_targets);
    aethermind::cpu::DotProductF32MultiTarget(lhs.data(), rhs.data(), n, num_targets,
                                              rhs_stride, 1, 1, explicit_unit.data());
    EXPECT_EQ(explicit_unit, dispatched);
#if defined(DOT_PRODUCT_HAS_AVX2_FMA_KERNEL)
    const bool expect_avx2 = capabilities->effective_features.Contains(aethermind::CpuFeature::kAvx2) &&
                             capabilities->effective_features.Contains(aethermind::CpuFeature::kFma);
    std::vector<float> core(num_targets);
    if (expect_avx2) {
        DotProductF32MultiTargetAvx2(lhs.data(), rhs.data(), n, num_targets,
                                     rhs_stride, core.data());
    } else {
        DotProductF32MultiTargetScalar(lhs.data(), rhs.data(), n, num_targets,
                                       rhs_stride, core.data());
    }
#else
    std::vector<float> core(num_targets);
    DotProductF32MultiTargetScalar(lhs.data(), rhs.data(), n, num_targets,
                                   rhs_stride, core.data());
#endif
    EXPECT_EQ(dispatched, core);
}

} // namespace

TEST(CPUKernelDotProduct, MultiTargetMatchesGoldenAcrossShapes) {
    const std::size_t sizes[] = {0, 1, 8, 15, 16, 31, 33, 64, 65, 1024};
    const std::size_t target_counts[] = {1, 3, 4, 5, 8};
    for (const std::size_t n: sizes) {
        const std::vector<float> lhs = MakeValues(n);
        for (const std::size_t num_targets: target_counts) {
            for (const std::size_t stride: {n, n + 3}) {
                SCOPED_TRACE("n=" + std::to_string(n) + " targets=" + std::to_string(num_targets) +
                             " stride=" + std::to_string(stride));
                const std::vector<float> rhs = MakeMatrix(num_targets, stride, n);
                std::vector<float> actual(num_targets);
                aethermind::cpu::DotProductF32MultiTarget(lhs.data(), rhs.data(), n, num_targets,
                                                          stride, actual.data());
                ExpectMultiNearGolden(lhs, rhs, n, num_targets, stride, actual);
            }
        }
    }
}

TEST(CPUKernelDotProduct, MultiTargetZeroLengthWritesPlusZeroPerTarget) {
    constexpr std::size_t kTargets = 5;
    std::vector<float> actual(kTargets, -1.0F);
    aethermind::cpu::DotProductF32MultiTarget(nullptr, nullptr, 0, kTargets, 8, actual.data());
    for (const float value: actual) {
        EXPECT_EQ(value, +0.0F);
    }
}

TEST(CPUKernelDotProduct, MultiTargetZeroTargetsIsNoOp) {
    float dummy = 0.0F;
    std::vector<float> out{1.0F, 2.0F, 3.0F};
    aethermind::cpu::DotProductF32MultiTarget(&dummy, &dummy, 16, 0, 16, out.data());
    EXPECT_EQ(out, (std::vector<float>{1.0F, 2.0F, 3.0F}));
}

TEST(CPUKernelDotProduct, MultiTargetStridedMatchesDoubleGoldenAcrossTargetStrides) {
    constexpr std::size_t kSize = 7;
    constexpr std::size_t kTargets = 5;
    constexpr std::size_t kLhsStride = 2;
    constexpr std::size_t kRhsKStride = 7;
    constexpr std::size_t kRhsLength = (kSize - 1) * kRhsKStride + 1;
    const std::vector<float> lhs = MakeValues((kSize - 1) * kLhsStride + 1);
    const std::size_t target_strides[] = {0, 1, kRhsLength + 3};
    for (const std::size_t rhs_stride: target_strides) {
        SCOPED_TRACE(rhs_stride);
        const std::vector<float> rhs = MakeValues((kTargets - 1) * rhs_stride + kRhsLength);
        std::vector<float> actual(kTargets);
        aethermind::cpu::DotProductF32MultiTarget(lhs.data(), rhs.data(), kSize, kTargets,
                                                  rhs_stride, kLhsStride, kRhsKStride, actual.data());
        ExpectMultiNearGolden(lhs, rhs, kSize, kTargets, rhs_stride, actual, kLhsStride, kRhsKStride);
    }
}

TEST(CPUKernelDotProduct, MultiTargetStridedWritesInTargetOrderWhenOutputAliasesInput) {
    std::vector<float> lhs{1, 0, 2, 0, 3, 0, 4};
    const float rhs[] = {2, 0, 1, 0, 3, 0, 1};
    aethermind::cpu::DotProductF32MultiTarget(lhs.data(), rhs, 4, 4, 0, 2, 2, lhs.data());
    EXPECT_EQ(lhs, (std::vector<float>{17, 49, 49, 96, 3, 0, 4}));
}

TEST(CPUKernelDotProduct, MultiTargetStridedZeroLengthWritesPlusZero) {
    float out[] = {-1.0f, -1.0f, -1.0f};
    aethermind::cpu::DotProductF32MultiTarget(nullptr, nullptr, 0, std::size(out), 8, 2, 3, out);
    for (const float value: out) {
        EXPECT_EQ(value, 0.0f);
        EXPECT_FALSE(std::signbit(value));
    }
}

TEST(CPUKernelDotProduct, MultiTargetStridedZeroTargetsIsNoOp) {
    float out[] = {1.0f, 2.0f, 3.0f};
    aethermind::cpu::DotProductF32MultiTarget(nullptr, nullptr, 16, 0, 8, 2, 3, out);
    EXPECT_EQ(out[0], 1.0f);
    EXPECT_EQ(out[1], 2.0f);
    EXPECT_EQ(out[2], 3.0f);
}

TEST(CPUKernelDotProduct, MultiTargetScalarCoreMatchesGolden) {
    constexpr std::size_t kSize = 1000;
    constexpr std::size_t kTargets = 6;
    constexpr std::size_t kStride = kSize + 3;
    const std::vector<float> lhs = MakeValues(kSize);
    const std::vector<float> rhs = MakeMatrix(kTargets, kStride, kSize);
    std::vector<float> actual(kTargets);
    DotProductF32MultiTargetScalar(lhs.data(), rhs.data(), kSize, kTargets,
                                   kStride, actual.data());
    ExpectMultiNearGolden(lhs, rhs, kSize, kTargets, kStride, actual);
}

TEST(CPUKernelDotProduct, MultiTargetScalarMatchesSingleTargetAcrossBlocks) {
    const std::size_t sizes[] = {4, 5, 6, 7, 33, 1001};
    const std::size_t target_counts[] = {2, 3, 4, 5, 6, 7, 8};
    for (const std::size_t n: sizes) {
        std::vector<float> lhs = MakeValues(n);
        for (float& value: lhs) {
            value *= 0.1f;
        }
        for (const std::size_t num_targets: target_counts) {
            for (const std::size_t stride: {std::size_t{0}, n / 2, n + 3}) {
                SCOPED_TRACE(testing::Message() << "n=" << n << " targets=" << num_targets << " stride=" << stride);
                const std::vector<float> rhs = MakeMatrix(num_targets, stride, n);
                std::vector<float> actual(num_targets);
                DotProductF32MultiTargetScalar(lhs.data(), rhs.data(), n, num_targets, stride, actual.data());
                for (std::size_t t = 0; t < num_targets; ++t) {
                    EXPECT_EQ(actual[t], DotProductF32Scalar(lhs.data(), rhs.data() + t * stride, n)) << "t=" << t;
                }
            }
        }
    }
}

TEST(CPUKernelDotProduct, MultiTargetScalarPreservesWritesToOverlappingInput) {
    constexpr std::size_t kSize = 9;
    constexpr std::size_t kTargets = 6;
    constexpr std::size_t kStride = kSize;
    for (const bool overlaps_lhs: {false, true}) {
        SCOPED_TRACE(overlaps_lhs);
        std::vector<float> lhs = MakeValues(kSize);
        std::vector<float> rhs = MakeMatrix(kTargets, kStride, kSize);
        std::vector<float> expected_lhs = lhs;
        std::vector<float> expected_rhs = rhs;
        float* out = overlaps_lhs ? lhs.data() : rhs.data() + kStride;
        float* expected_out = overlaps_lhs ? expected_lhs.data() : expected_rhs.data() + kStride;
        for (std::size_t t = 0; t < kTargets; ++t) {
            expected_out[t] = DotProductF32Scalar(expected_lhs.data(), expected_rhs.data() + t * kStride, kSize);
        }

        DotProductF32MultiTargetScalar(lhs.data(), rhs.data(), kSize, kTargets, kStride, out);
        EXPECT_EQ(lhs, expected_lhs);
        EXPECT_EQ(rhs, expected_rhs);
    }
}

TEST(CPUKernelDotProduct, MultiTargetScalarZeroLengthAcceptsNullInputs) {
    float out[] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
    DotProductF32MultiTargetScalar(nullptr, nullptr, 0, std::size(out), 8, out);
    for (const float value: out) {
        EXPECT_EQ(value, 0.0f);
        EXPECT_FALSE(std::signbit(value));
    }
}

#if defined(DOT_PRODUCT_HAS_AVX2_FMA_KERNEL)
TEST(CPUKernelDotProduct, MultiTargetAvx2CoreMatchesGolden) {
    constexpr std::size_t kSize = 1000;
    constexpr std::size_t kTargets = 6;
    constexpr std::size_t kStride = kSize + 3;
    const std::vector<float> lhs = MakeValues(kSize);
    const std::vector<float> rhs = MakeMatrix(kTargets, kStride, kSize);
    std::vector<float> actual(kTargets);
    DotProductF32MultiTargetAvx2(lhs.data(), rhs.data(), kSize, kTargets,
                                 kStride, actual.data());
    ExpectMultiNearGolden(lhs, rhs, kSize, kTargets, kStride, actual);
}
#endif

TEST(CPUKernelDotProduct, MultiTargetDispatchMatchesSelectedCore) {
    constexpr std::size_t kSize = 100;
    constexpr std::size_t kTargets = 7;
    constexpr std::size_t kStride = kSize + 5;
    const std::vector<float> lhs = MakeValues(kSize);
    const std::vector<float> rhs = MakeMatrix(kTargets, kStride, kSize);
    ExpectMultiDispatchMatchesCore(lhs, rhs, kSize, kTargets, kStride);
}

} // namespace
