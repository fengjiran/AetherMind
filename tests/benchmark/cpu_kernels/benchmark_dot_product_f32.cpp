#include <benchmark/benchmark.h>

#include "backend/cpu/kernels/dot_product/dot_product_internal.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

std::vector<float> MakeValues(std::size_t n, std::size_t seed) {
    std::vector<float> values(n);
    for (std::size_t i = 0; i < n; ++i) {
        values[i] = static_cast<float>((i + seed) & 0xFF) * 0.1F;
    }
    return values;
}

void BM_CPUKernel_DotProductF32(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    std::vector<float> a = MakeValues(n, 0);
    std::vector<float> b = MakeValues(n, 255);

    for (auto _: state) {
        // Mirrors the production consumer contract: per-ISA translation units
        // call the core their build guarantees, so the benchmark selects at
        // compile time.
#if defined(DOT_PRODUCT_HAS_AVX2_FMA_KERNEL)
        float result = aethermind::cpu::detail::DotProductF32Avx2(a.data(), b.data(), n);
#else
        float result = aethermind::cpu::detail::DotProductF32Scalar(a.data(), b.data(), n);
#endif
        benchmark::DoNotOptimize(result);
    }

    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(n) * static_cast<std::int64_t>(sizeof(float) * 2));
}

BENCHMARK(BM_CPUKernel_DotProductF32)
        ->Arg(4)
        ->Arg(12)
        ->Arg(20)
        ->Arg(36)
        ->Arg(68)
        ->Arg(128)
        ->Arg(1024)
        ->Arg(8192)
        ->Arg(65536)
        ->Arg(1 << 20)
        ->ArgName("N");

} // namespace
