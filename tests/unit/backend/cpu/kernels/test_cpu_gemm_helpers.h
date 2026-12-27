#ifndef AETHERMIND_TEST_CPU_GEMM_HELPERS_H
#define AETHERMIND_TEST_CPU_GEMM_HELPERS_H

#include "aethermind/backend/cpu/cpu_info.h"
#include "backend/cpu/kernels/gemm/gemm_a32_b32_policy.h"
#include "backend/cpu/kernels/gemm/gemm_internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

namespace aethermind::test {

using GemmRunner = void (*)(const cpu::detail::GemmArgs&) noexcept;

inline float TestValue(size_t index) {
    return static_cast<float>(static_cast<int64_t>((index * 17U + 5U) % 29U) - 14) * 0.125F;
}

inline void FillValues(std::vector<float>& values) {
    for (size_t index = 0; index < values.size(); ++index) {
        values[index] = TestValue(index);
    }
}

inline bool CanExecuteAvx2Fma() {
    const auto capabilities = cpu::DetectCpuCapabilities();
    return capabilities.ok() &&
           capabilities->effective_features.Contains(CpuFeature::kAvx2) &&
           capabilities->effective_features.Contains(CpuFeature::kFma);
}

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
inline void RunGemmViaSelector(const cpu::detail::GemmArgs& args) noexcept {
    switch (cpu::detail::SelectF32RhsContiguityAvx2(args)) {
        case cpu::detail::F32RhsContiguity::kKContig:
            cpu::detail::RunGemmA32B32RhsKContigAvx2(args);
            return;
        case cpu::detail::F32RhsContiguity::kNContig:
            cpu::detail::RunGemmA32B32RhsNContigAvx2(args);
            return;
        case cpu::detail::F32RhsContiguity::kUnsupported:
            break;
    }
    cpu::detail::RunGemmA32B32Scalar(args);
}
#endif

inline void ExpectGemmNearReference(const cpu::detail::GemmArgs& candidate_args,
                                    const cpu::detail::GemmArgs& reference_args,
                                    GemmRunner run_candidate,
                                    float absolute_tolerance = -1.0F,
                                    float relative_tolerance = 2.0e-4F) {
    run_candidate(candidate_args);
    cpu::detail::RunGemmA32B32Reference(reference_args);

    const float scale_adjusted_absolute_tolerance =
            absolute_tolerance >= 0.0F
                    ? absolute_tolerance
                    : 2.0e-4F + 2.0e-5F * std::sqrt(static_cast<float>(candidate_args.k));
    for (int64_t row = 0; row < candidate_args.m; ++row) {
        for (int64_t col = 0; col < candidate_args.n; ++col) {
            const float actual = reinterpret_cast<const float*>(candidate_args.c)[row * candidate_args.c_m_stride +
                                                                                  col * candidate_args.c_n_stride];
            const float expected = reinterpret_cast<const float*>(reference_args.c)[row * reference_args.c_m_stride +
                                                                                    col * reference_args.c_n_stride];
            const float absolute_error = std::fabs(actual - expected);
            const float relative_error = absolute_error / std::max(std::fabs(expected), 1.0e-6F);
            EXPECT_TRUE(absolute_error <= scale_adjusted_absolute_tolerance ||
                        relative_error <= relative_tolerance)
                    << "row=" << row << " col=" << col << " actual=" << actual
                    << " expected=" << expected << " absolute_error=" << absolute_error
                    << " relative_error=" << relative_error;
        }
    }
}

} // namespace aethermind::test

#endif
