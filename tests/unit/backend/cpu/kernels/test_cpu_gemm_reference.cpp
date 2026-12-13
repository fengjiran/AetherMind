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
            .layout = cpu::detail::GemmLayout::kRowMajor,
            .trans_a = cpu::detail::GemmTranspose::kNoTrans,
            .trans_b = cpu::detail::GemmTranspose::kTrans,
            .m = 2,
            .n = 2,
            .k = 3,
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .lda = 5,
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .ldb = 4,
            .c = reinterpret_cast<std::byte*>(output.data()),
            .ldc = 4,
    };
    ASSERT_EQ(args.a_m_stride(), 5);
    ASSERT_EQ(args.a_k_stride(), 1);
    ASSERT_EQ(args.b_k_stride(), 1);
    ASSERT_EQ(args.b_n_stride(), 4);
    ASSERT_EQ(args.c_m_stride(), 4);
    ASSERT_EQ(args.c_n_stride(), 1);

    cpu::detail::RunGemmA32W32Reference(args);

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
            .layout = cpu::detail::GemmLayout::kColMajor,
            .trans_a = cpu::detail::GemmTranspose::kTrans,
            .trans_b = cpu::detail::GemmTranspose::kNoTrans,
            .m = 2,
            .n = 2,
            .k = 3,
            .a = reinterpret_cast<const std::byte*>(lhs.data()),
            .lda = 5,
            .b = reinterpret_cast<const std::byte*>(rhs.data()),
            .ldb = 4,
            .c = reinterpret_cast<std::byte*>(output.data()),
            .ldc = 2,
    };
    ASSERT_EQ(args.a_m_stride(), 5);
    ASSERT_EQ(args.a_k_stride(), 1);
    ASSERT_EQ(args.b_k_stride(), 1);
    ASSERT_EQ(args.b_n_stride(), 4);
    ASSERT_EQ(args.c_m_stride(), 1);
    ASSERT_EQ(args.c_n_stride(), 2);

    cpu::detail::RunGemmA32W32Reference(args);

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

    cpu::detail::RunGemmA32W32Reference(cpu::detail::MakeGemmArgsFromStrides(reinterpret_cast<const std::byte*>(lhs.data()), reinterpret_cast<const std::byte*>(rhs.data()), reinterpret_cast<std::byte*>(output.data()), 1, 2, 2, 2, 1, 2, 1, 2, 1));

    EXPECT_FLOAT_EQ(output[0], 11.0F);
    EXPECT_FLOAT_EQ(output[1], 4.0F);
}

TEST(CPUKernelGemmReference, ZeroInnerDimensionWritesZeroWithoutInputPointers) {
    std::array<float, 10> output{};
    output.fill(3.0F);

    cpu::detail::RunGemmA32W32Reference(cpu::detail::MakeGemmArgsFromStrides(nullptr, nullptr, reinterpret_cast<std::byte*>(output.data()), 2, 3, 0, 0, 0, 0, 0, 5, 1));

    EXPECT_FLOAT_EQ(output[0], 0.0F);
    EXPECT_FLOAT_EQ(output[1], 0.0F);
    EXPECT_FLOAT_EQ(output[2], 0.0F);
    EXPECT_FLOAT_EQ(output[5], 0.0F);
    EXPECT_FLOAT_EQ(output[6], 0.0F);
    EXPECT_FLOAT_EQ(output[7], 0.0F);
}

TEST(CPUKernelGemmReference, EmptyOutputIsNoOp) {
    cpu::detail::RunGemmA32W32Reference(cpu::detail::MakeGemmArgsFromStrides(nullptr, nullptr, nullptr, 0, 3, 2, 0, 0, 0, 0, 0, 0));
}

cpu::detail::GemmArgs ValidContract() {
    static std::array<float, 16> storage{};
    return cpu::detail::GemmArgs{
            .layout = cpu::detail::GemmLayout::kRowMajor,
            .trans_a = cpu::detail::GemmTranspose::kNoTrans,
            .trans_b = cpu::detail::GemmTranspose::kTrans,
            .m = 2,
            .n = 2,
            .k = 3,
            .a = reinterpret_cast<const std::byte*>(storage.data()),
            .lda = 3,
            .b = reinterpret_cast<const std::byte*>(storage.data()),
            .ldb = 3,
            .c = reinterpret_cast<std::byte*>(storage.data()),
            .ldc = 2,
    };
}

TEST(CPUKernelGemmValidate, AcceptsTheOnlyImplementedNumericMode) {
    EXPECT_TRUE(cpu::detail::ValidateGemmArgs(ValidContract()).ok());
}

TEST(CPUKernelGemmValidate, RejectsUnknownStorageLayout) {
    auto args = ValidContract();
    args.layout = static_cast<cpu::detail::GemmLayout>(0);
    EXPECT_EQ(cpu::detail::ValidateGemmArgs(args), StatusCode::kInvalidArgument);
}

TEST(CPUKernelGemmValidate, RejectsConjugateTransposeInsteadOfAliasingIt) {
    auto args = ValidContract();
    args.trans_b = cpu::detail::GemmTranspose::kConjTrans;
    EXPECT_EQ(cpu::detail::ValidateGemmArgs(args), StatusCode::kUnimplemented);
}

TEST(CPUKernelGemmValidate, RejectsNegativeExtents) {
    auto args = ValidContract();
    args.m = -1;
    EXPECT_EQ(cpu::detail::ValidateGemmArgs(args), StatusCode::kInvalidArgument);
}

TEST(CPUKernelGemmValidate, RejectsUnimplementedScaling) {
    auto args = ValidContract();
    args.alpha = 2.0F;
    EXPECT_EQ(cpu::detail::ValidateGemmArgs(args), StatusCode::kUnimplemented);

    args = ValidContract();
    args.beta = 1.0F;
    EXPECT_EQ(cpu::detail::ValidateGemmArgs(args), StatusCode::kUnimplemented);
}

// A NoTrans operand stores [M,K]; row storage bounds lda by K.
TEST(CPUKernelGemmValidate, RejectsLeadingDimensionBelowStoredRowWidth) {
    auto args = ValidContract();
    args.lda = 2;
    EXPECT_EQ(cpu::detail::ValidateGemmArgs(args), StatusCode::kInvalidArgument);
}

// A transposed B stores [N,K]; row storage then bounds ldb by K, not N.
TEST(CPUKernelGemmValidate, RejectsTransposedLeadingDimensionBelowStoredRowWidth) {
    auto args = ValidContract();
    args.ldb = 2;
    EXPECT_EQ(cpu::detail::ValidateGemmArgs(args), StatusCode::kInvalidArgument);
}

TEST(CPUKernelGemmValidate, AcceptsColumnMajorLeadingDimensionsOfTheStoredRows) {
    auto args = ValidContract();
    args.layout = cpu::detail::GemmLayout::kColMajor;
    args.trans_a = cpu::detail::GemmTranspose::kTrans;
    args.trans_b = cpu::detail::GemmTranspose::kNoTrans;
    args.lda = 3;
    args.ldb = 3;
    args.ldc = 2;
    EXPECT_TRUE(cpu::detail::ValidateGemmArgs(args).ok());
}

TEST(CPUKernelGemmValidate, RejectsEmptyOutputWithoutStorage) {
    auto args = ValidContract();
    args.m = 0;
    args.c = nullptr;
    EXPECT_TRUE(cpu::detail::ValidateGemmArgs(args).ok());

    args = ValidContract();
    args.c = nullptr;
    EXPECT_EQ(cpu::detail::ValidateGemmArgs(args), StatusCode::kInvalidArgument);
}

TEST(CPUKernelGemmValidate, AllowsNullOperandsOnlyForZeroReduction) {
    auto args = ValidContract();
    args.k = 0;
    args.a = nullptr;
    args.b = nullptr;
    EXPECT_TRUE(cpu::detail::ValidateGemmArgs(args).ok());

    args = ValidContract();
    args.a = nullptr;
    EXPECT_EQ(cpu::detail::ValidateGemmArgs(args), StatusCode::kInvalidArgument);
}

} // namespace
