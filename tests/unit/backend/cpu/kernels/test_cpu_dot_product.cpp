#include "backend/cpu/kernels/dot_product/dot_product_internal.h"

#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <iterator>
#include <vector>

namespace {

using aethermind::cpu::detail::DotProductF32Scalar;
#if defined(DOT_PRODUCT_HAS_AVX2_FMA_KERNEL)
using aethermind::cpu::detail::DotProductF32Avx2;
#endif

// Mirrors the production consumer contract: per-ISA translation units call
// the core their build guarantees, so tests select at compile time.
float SelectedCore(const float* a, const float* b, std::size_t n) {
#if defined(DOT_PRODUCT_HAS_AVX2_FMA_KERNEL)
    return DotProductF32Avx2(a, b, n);
#else
    return DotProductF32Scalar(a, b, n);
#endif
}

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
        const float actual = SelectedCore(a.data(), b.data(), n);
        ExpectNearGolden(a, b, actual);
    }
}

TEST(CPUKernelDotProduct, ZeroLengthReturnsPlusZero) {
    const float actual = SelectedCore(static_cast<const float*>(nullptr),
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
            const float actual = DotProductF32Scalar(strided_lhs.data(), strided_rhs.data(), n, lhs_stride, rhs_stride);
            ExpectNearGolden(lhs, rhs, actual);
            EXPECT_EQ(actual, DotProductF32Scalar(lhs.data(), rhs.data(), n));
        }
    }
}

TEST(CPUKernelDotProduct, StridedZeroLengthReturnsPlusZero) {
    const float actual = DotProductF32Scalar(nullptr, nullptr, 0, 2, 3);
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
        const float actual = SelectedCore(a.data(), b.data(), kSize);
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

} // namespace
