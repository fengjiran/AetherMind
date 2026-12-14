#include "backend/cpu/kernels/gemm/gemm_internal.h"

#include <array>
#include <gtest/gtest.h>

namespace {

using namespace aethermind;

TEST(CPUKernelGemmReference, ComputesStridedMatrices) {
    // A is row-major with padded rows (lda > K); B is stored as [N,K] and read
    // transposed, so its N stride is the padded pitch; C is row-major with
    // padded rows (ldc > N).
    std::array<float, 10> lhs{};
    std::array<float, 8> rhs{};
    std::array<float, 8> output{};
    lhs[0] = 1.0F;
    lhs[1] = 2.0F;
    lhs[2] = 3.0F;
    lhs[5] = 4.0F;
    lhs[6] = 5.0F;
    lhs[7] = 6.0F;
    rhs[0] = 1.0F;
    rhs[1] = 2.0F;
    rhs[2] = 3.0F;
    rhs[4] = 4.0F;
    rhs[5] = 5.0F;
    rhs[6] = 6.0F;

    const cpu::detail::GemmArgs args{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(output.data()),
            .m = 2,
            .n = 2,
            .k = 3,
            .a_m_stride = 5,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = 4,
            .c_m_stride = 4,
            .c_n_stride = 1,
    };

    cpu::detail::RunGemmA32B32Reference(args);

    EXPECT_FLOAT_EQ(output[0], 14.0F);
    EXPECT_FLOAT_EQ(output[1], 32.0F);
    EXPECT_FLOAT_EQ(output[4], 32.0F);
    EXPECT_FLOAT_EQ(output[5], 77.0F);
}

TEST(CPUKernelGemmReference, ComputesColumnMajorContract) {
    // Col-major A read transposed is the same row-major memory as the test
    // above; col-major C exercises the output-transposed accessors.
    std::array<float, 10> lhs{};
    std::array<float, 8> rhs{};
    std::array<float, 8> output{};
    lhs[0] = 1.0F;
    lhs[1] = 2.0F;
    lhs[2] = 3.0F;
    lhs[5] = 4.0F;
    lhs[6] = 5.0F;
    lhs[7] = 6.0F;
    rhs[0] = 1.0F;
    rhs[1] = 2.0F;
    rhs[2] = 3.0F;
    rhs[4] = 4.0F;
    rhs[5] = 5.0F;
    rhs[6] = 6.0F;

    const cpu::detail::GemmArgs args{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(output.data()),
            .m = 2,
            .n = 2,
            .k = 3,
            .a_m_stride = 5,
            .a_k_stride = 1,
            .b_k_stride = 1,
            .b_n_stride = 4,
            .c_m_stride = 1,
            .c_n_stride = 2,
    };

    cpu::detail::RunGemmA32B32Reference(args);

    EXPECT_FLOAT_EQ(output[0], 14.0F);
    EXPECT_FLOAT_EQ(output[2], 32.0F);
    EXPECT_FLOAT_EQ(output[1], 32.0F);
    EXPECT_FLOAT_EQ(output[3], 77.0F);
}

TEST(CPUKernelGemmReference, OverwritesExistingOutputInsteadOfAccumulating) {
    constexpr std::array<float, 2> lhs = {2.0F, -3.0F};
    constexpr std::array<float, 4> rhs = {
            4.0F,
            5.0F,
            -1.0F,
            2.0F,
    };
    std::array<float, 2> output = {100.0F, -100.0F};

    cpu::detail::RunGemmA32B32Reference(cpu::detail::GemmArgs{
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .c = reinterpret_cast<std::byte*>(output.data()),
            .m = 1,
            .n = 2,
            .k = 2,
            .a_m_stride = 2,
            .a_k_stride = 1,
            .b_k_stride = 2,
            .b_n_stride = 1,
            .c_m_stride = 2,
            .c_n_stride = 1,
    });

    EXPECT_FLOAT_EQ(output[0], 11.0F);
    EXPECT_FLOAT_EQ(output[1], 4.0F);
}

TEST(CPUKernelGemmReference, ZeroInnerDimensionWritesZeroWithoutInputPointers) {
    std::array<float, 10> output{};
    output.fill(3.0F);

    cpu::detail::RunGemmA32B32Reference(cpu::detail::GemmArgs{
            .a = nullptr,
            .b = nullptr,
            .c = reinterpret_cast<std::byte*>(output.data()),
            .m = 2,
            .n = 3,
            .k = 0,
            .a_m_stride = 0,
            .a_k_stride = 0,
            .b_k_stride = 0,
            .b_n_stride = 0,
            .c_m_stride = 5,
            .c_n_stride = 1,
    });

    EXPECT_FLOAT_EQ(output[0], 0.0F);
    EXPECT_FLOAT_EQ(output[1], 0.0F);
    EXPECT_FLOAT_EQ(output[2], 0.0F);
    EXPECT_FLOAT_EQ(output[5], 0.0F);
    EXPECT_FLOAT_EQ(output[6], 0.0F);
    EXPECT_FLOAT_EQ(output[7], 0.0F);
}

TEST(CPUKernelGemmReference, EmptyOutputIsNoOp) {
    cpu::detail::RunGemmA32B32Reference(cpu::detail::GemmArgs{
            .a = nullptr,
            .b = nullptr,
            .c = nullptr,
            .m = 0,
            .n = 3,
            .k = 2,
            .a_m_stride = 0,
            .a_k_stride = 0,
            .b_k_stride = 0,
            .b_n_stride = 0,
            .c_m_stride = 0,
            .c_n_stride = 0,
    });
}

} // namespace
