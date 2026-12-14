#include "aethermind/backend/cpu/kernels/common/a16_utils.h"
#include "gemm_internal.h"

#include <cstring>

namespace aethermind::cpu::detail {

bool IsBf16NativeDotProductSafe(const std::byte* lhs,
                                const std::byte* rhs,
                                int64_t element_count) noexcept {
    for (int64_t index = 0; index < element_count; ++index) {
        uint16_t lhs_bits = 0;
        uint16_t rhs_bits = 0;
        std::memcpy(&lhs_bits, lhs + index * sizeof(uint16_t), sizeof(lhs_bits));
        std::memcpy(&rhs_bits, rhs + index * sizeof(uint16_t), sizeof(rhs_bits));
        const unsigned lhs_exponent = (lhs_bits >> 7U) & 0xFFU;
        const unsigned rhs_exponent = (rhs_bits >> 7U) & 0xFFU;
        if (lhs_exponent == 0xFFU || rhs_exponent == 0xFFU) {
            return false;
        }
        if ((lhs_bits & 0x7FFFU) == 0 || (rhs_bits & 0x7FFFU) == 0) {
            continue;
        }
        if (lhs_exponent == 0 || rhs_exponent == 0) {
            return false;
        }

        // A normal BF16 product is an integer multiple of
        // 2^(e_lhs + e_rhs - 14). Requiring e_lhs + e_rhs >= -112
        // makes every product, and every rounded partial sum, a multiple of
        // FLT_MIN. Even cancellation then cannot create a nonzero subnormal.
        // Biased exponents add 254. The upper bound also excludes products
        // near F32 overflow; unusual magnitudes use the reference unchanged.
        const unsigned exponent_sum = lhs_exponent + rhs_exponent;
        if (exponent_sum < 142U || exponent_sum > 379U) {
            return false;
        }
    }
    return true;
}

Status RunGemmA16B16Reference(const GemmA16B16Args& params) noexcept {
    const GemmArgs& args = params.gemm;
    if (args.m == 0 || args.n == 0) {
        return Status::Ok();
    }

    const size_t input_bytes = A16ElementBytes(params.operand_dtype);
    const size_t rhs_bytes = A16ElementBytes(params.operand_dtype);
    const size_t output_bytes = A16ElementBytes(params.output_dtype);

    const int64_t lhs_m_stride = args.a_m_stride();
    const int64_t lhs_k_stride = args.a_k_stride();
    const int64_t rhs_k_stride = args.b_k_stride();
    const int64_t rhs_n_stride = args.b_n_stride();
    const int64_t output_m_stride = args.c_m_stride();
    const int64_t output_n_stride = args.c_n_stride();

    if (args.k == 0) {
        const float zero = 0.0f;
        for (int64_t row = 0; row < args.m; ++row) {
            for (int64_t col = 0; col < args.n; ++col) {
                std::byte* const destination =
                        args.c +
                        (row * output_m_stride + col * output_n_stride) *
                                output_bytes;
                if (params.output_dtype == DataType::Float32()) {
                    std::memcpy(destination, &zero, sizeof(zero));
                } else {
                    const uint16_t zero_bits = 0U;
                    std::memcpy(destination, &zero_bits, sizeof(zero_bits));
                }
            }
        }
        return Status::Ok();
    }

    for (int64_t row = 0; row < args.m; ++row) {
        for (int64_t col = 0; col < args.n; ++col) {
            const std::byte* const rhs_row =
                    args.b + (col * rhs_n_stride) * rhs_bytes;
            float sum = 0.0f;
            for (int64_t k = 0; k < args.k; ++k) {
                const std::byte* const input_element =
                        args.a +
                        (row * lhs_m_stride + k * lhs_k_stride) *
                                input_bytes;
                const std::byte* const rhs_element =
                        rhs_row + (k * rhs_k_stride) * rhs_bytes;
                sum += LoadA16Element(input_element, params.operand_dtype) *
                       LoadA16Element(rhs_element, params.operand_dtype);
            }
            std::byte* const destination =
                    args.c +
                    (row * output_m_stride + col * output_n_stride) *
                            output_bytes;
            StoreA16Element(destination, sum, params.output_dtype);
        }
    }
    return Status::Ok();
}

} // namespace aethermind::cpu::detail
