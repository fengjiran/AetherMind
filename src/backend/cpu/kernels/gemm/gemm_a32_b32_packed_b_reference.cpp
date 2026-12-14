#include "aethermind/backend/cpu/cpu_packed_weight_layout.h"
#include "aethermind/base/macros.h"
#include "gemm_a32_b32_packed_b_internal.h"
#include "gemm_internal.h"

#include <cstddef>
#include <cstdint>

namespace aethermind::cpu::detail {

Status ValidatePackedBArgs(const PackedGemmF32Args& packed) noexcept {
    const GemmArgs& args = packed.gemm;
    if (args.b != nullptr || args.b_k_stride != 0 || args.b_n_stride != 0) {
        return Status::InvalidArgument(
                "Packed GEMM carries its B operand in packed_b, not in a strided B operand");
    }
    if (args.m < 0 || args.n < 0 || args.k < 0 || packed.logical_n < 0 ||
        packed.logical_k < 0 || args.k != packed.logical_k ||
        packed.weight_n_offset < 0 || packed.n_blocks < 0 ||
        packed.weight_n_offset > packed.logical_n ||
        args.n > packed.logical_n - packed.weight_n_offset) {
        return Status::InvalidArgument(
                "Packed GEMM received invalid logical dimensions or output slice");
    }
    const int64_t expected_blocks =
            packed.logical_n / cpu::kCpuBPanelF32Kc512Nr16NR +
            (packed.logical_n % cpu::kCpuBPanelF32Kc512Nr16NR != 0);
    if (packed.n_blocks != expected_blocks) {
        return Status::InvalidArgument(
                "Packed GEMM n_blocks does not match its logical N dimension");
    }
    AM_ASSIGN_OR_RETURN(const size_t required_bytes,
                        cpu::CpuBPanelF32Kc512Nr16PackedByteSize(
                                packed.logical_n, packed.logical_k));
    if (packed.packed_nbytes != required_bytes ||
        (required_bytes != 0 &&
         (packed.packed_b == nullptr ||
          reinterpret_cast<std::uintptr_t>(packed.packed_b) %
                          cpu::kCpuBPanelF32Kc512Nr16Alignment !=
                  0))) {
        return Status::InvalidArgument(
                "Packed GEMM artifact does not match its bpanel byte/alignment contract");
    }
    return Status::Ok();
}

Status RunGemmA32B32PackedBReference(const PackedGemmF32Args& packed) noexcept {
    AM_RETURN_IF_ERROR(ValidatePackedBArgs(packed));
    const GemmArgs& args = packed.gemm;
    if (args.m == 0 || args.n == 0) {
        return Status::Ok();
    }
    if (args.c == nullptr) {
        return Status::InvalidArgument("Packed GEMM requires non-null output data");
    }
    if (args.k > 0 && args.a == nullptr) {
        return Status::InvalidArgument("Packed GEMM requires non-null input data");
    }
    RunPackedBReferenceValidated(packed);
    return Status::Ok();
}

void RunPackedBReferenceValidated(const PackedGemmF32Args& packed) noexcept {
    const GemmArgs& args = packed.gemm;
    float* const output_data = reinterpret_cast<float*>(args.c);
    const int64_t lhs_m_stride = args.a_m_stride;
    const int64_t lhs_k_stride = args.a_k_stride;
    const int64_t output_m_stride = args.c_m_stride;
    const int64_t output_n_stride = args.c_n_stride;
    if (args.k == 0) {
        for (int64_t row = 0; row < args.m; ++row) {
            for (int64_t col = 0; col < args.n; ++col) {
                output_data[row * output_m_stride +
                            col * output_n_stride] = 0.0f;
            }
        }
        return;
    }
    const float* const lhs_data = reinterpret_cast<const float*>(args.a);
    const float* const packed_b_data = reinterpret_cast<const float*>(packed.packed_b);

    for (int64_t row = 0; row < args.m; ++row) {
        const float* const lhs_row = lhs_data + row * lhs_m_stride;
        float* const output_row = output_data + row * output_m_stride;
        for (int64_t col = 0; col < args.n; ++col) {
            const int64_t weight_n = packed.weight_n_offset + col;
            double sum = 0.0;
            for (int64_t k = 0; k < args.k; ++k) {
                sum += static_cast<double>(lhs_row[k * lhs_k_stride]) *
                       static_cast<double>(packed_b_data[cpu::CpuBPanelF32Kc512Nr16ElementIndex(weight_n, k, packed.n_blocks)]);
            }
            output_row[col * output_n_stride] = static_cast<float>(sum);
        }
    }
}

} // namespace aethermind::cpu::detail
