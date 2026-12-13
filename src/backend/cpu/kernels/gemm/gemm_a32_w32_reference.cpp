#include "gemm_internal.h"

namespace aethermind::cpu::detail {

void RunGemmA32W32Reference(const GemmArgs& args) noexcept {
    const auto* const lhs = reinterpret_cast<const float*>(args.a);
    const auto* const rhs = reinterpret_cast<const float*>(args.b);
    auto* const output = reinterpret_cast<float*>(args.c);

    if (args.m == 0 || args.n == 0) {
        return;
    }

    const int64_t lhs_m_stride = args.a_m_stride();
    const int64_t lhs_k_stride = args.a_k_stride();
    const int64_t rhs_k_stride = args.b_k_stride();
    const int64_t rhs_n_stride = args.b_n_stride();
    const int64_t output_m_stride = args.c_m_stride();
    const int64_t output_n_stride = args.c_n_stride();

    for (int64_t r = 0; r < args.m; ++r) {
        for (int64_t c = 0; c < args.n; ++c) {
            double sum = 0.0;
            for (int64_t inner = 0; inner < args.k; ++inner) {
                sum += static_cast<double>(lhs[r * lhs_m_stride + inner * lhs_k_stride]) *
                       static_cast<double>(rhs[inner * rhs_k_stride + c * rhs_n_stride]);
            }
            output[r * output_m_stride + c * output_n_stride] = static_cast<float>(sum);
        }
    }
}

} // namespace aethermind::cpu::detail
