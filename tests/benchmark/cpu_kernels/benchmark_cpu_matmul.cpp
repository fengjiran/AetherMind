#include "aethermind/backend/cpu/cpu_backend.h"
#include "aethermind/backend/kernel_context.h"
#include "aethermind/backend/kernel_types.h"
#include "backend/cpu/kernels/matmul/matmul_internal.h"

#include <algorithm>
#include <array>
#include <benchmark/benchmark.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using namespace aethermind;

Status RunReferenceCandidate(const KernelContext& context) noexcept {
    const auto* args = static_cast<const cpu::detail::MatMulPreparedArgs*>(context.kernel_params);
    return cpu::detail::RunMatMulF32Ref(args->matmul_args);
}

enum class MatMulBenchmarkPath {
    kProduction,
    kReference,
    kScalar,
    kAvx2,
};

void BM_MatMulA32B32Prepared(benchmark::State& state, MatMulBenchmarkPath path, bool transpose_rhs) {
    const int64_t batches = state.range(0);
    const int64_t m = state.range(1);
    const int64_t k = state.range(2);
    const int64_t n = state.range(3);
    const auto dtype = DataType::Float32();
    const KernelSelector selector{
            .device_type = DeviceType::kCPU,
            .act_dtype = dtype,
            .output_dtype = dtype,
            .weight_dtype = dtype,
            .weight_format = WeightFormat::kPlain,
            .phase = ExecPhase::kBoth,
    };
    CpuFeaturePolicy policy;
    if (path == MatMulBenchmarkPath::kScalar) {
        policy.disabled_features = CpuFeatureSet::From({CpuFeature::kAvx2});
    }
    const CpuBackend backend(policy);
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
    const auto avx2_fma = CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma});
    if (path == MatMulBenchmarkPath::kAvx2 && !backend.cpu_capabilities().effective_features.ContainsAll(avx2_fma)) {
        state.SkipWithMessage("AVX2 and FMA are required for this kernel");
        return;
    }
#endif
    const auto kernel = backend.PrepareKernel(
            OpType::kMatMul, selector, MatMulParams{.transpose_rhs = transpose_rhs});
    if (!kernel.ok()) {
        state.SkipWithError(kernel.status().ToString());
        return;
    }

    const int64_t lhs_shape[] = {batches, m, k};
    const int64_t lhs_strides[] = {m * k, k, 1};
    const int64_t rhs_shape[] = {transpose_rhs ? n : k, transpose_rhs ? k : n};
    const int64_t rhs_strides[] = {rhs_shape[1], 1};
    const int64_t output_shape[] = {batches, m, n};
    const int64_t output_strides[] = {m * n, n, 1};
    std::vector<float> lhs(static_cast<size_t>(batches * m * k));
    std::vector<float> rhs(static_cast<size_t>(k * n));
    std::vector<float> output(static_cast<size_t>(batches * m * n));
    for (size_t i = 0; i < lhs.size(); ++i) {
        lhs[i] = static_cast<float>(static_cast<int>(i % 79) - 39) / 41.0F;
    }
    for (size_t i = 0; i < rhs.size(); ++i) {
        rhs[i] = static_cast<float>(static_cast<int>(i % 59) - 29) / 31.0F;
    }

    const std::array inputs{
            TensorView{lhs.data(), dtype, lhs_shape, lhs_strides},
            TensorView{rhs.data(), dtype, rhs_shape, rhs_strides},
    };
    const std::array outputs{MutableTensorView{output.data(), dtype, output_shape, output_strides}};
    cpu::detail::MatMulPreparedArgs params;
    const auto binding = kernel->params_builder(
            KernelParamsBuildContext{.inputs = inputs, .outputs = outputs, .attrs = kernel->attrs}, &params);
    if (!binding.ok()) {
        state.SkipWithError(binding.ToString());
        return;
    }

    const KernelContext context{.kernel_params = &params, .attrs = kernel->attrs};
    const bool run_reference = path == MatMulBenchmarkPath::kReference;
    const KernelFunc run = run_reference ? &RunReferenceCandidate : kernel->fn;
    if (path != MatMulBenchmarkPath::kProduction) {
        const KernelFunc oracle = run_reference ? kernel->fn : &RunReferenceCandidate;
        const auto reference_status = oracle(context);
        if (!reference_status.ok()) {
            state.SkipWithError(reference_status.ToString());
            return;
        }
        const auto reference = output;
        const auto candidate_status = run(context);
        if (!candidate_status.ok()) {
            state.SkipWithError(candidate_status.ToString());
            return;
        }
        for (size_t i = 0; i < output.size(); ++i) {
            if (!std::isfinite(output[i]) || !std::isfinite(reference[i]) ||
                std::abs(output[i] - reference[i]) > 1.0e-4F * std::max(1.0F, std::abs(reference[i]))) {
                state.SkipWithError("MatMul candidate exceeded the FP32 error budget");
                return;
            }
        }
    }

    for (auto _: state) {
        const auto status = run(context);
        if (!status.ok()) {
            state.SkipWithError(status.ToString());
            break;
        }
        benchmark::ClobberMemory();
    }
}

void MatMulShapes(benchmark::Benchmark* benchmark) {
    benchmark->ArgNames({"Batch", "M", "K", "N"})
            ->Args({1, 1, 3, 2})
            ->Args({1, 1, 64, 64})
            ->Args({8, 1, 129, 129})
            ->Args({4, 16, 129, 65})
            ->Args({1, 64, 256, 128});
}

BENCHMARK_CAPTURE(BM_MatMulA32B32Prepared, ReferenceNContig, MatMulBenchmarkPath::kReference, false)->Apply(MatMulShapes);
BENCHMARK_CAPTURE(BM_MatMulA32B32Prepared, ScalarNContig, MatMulBenchmarkPath::kScalar, false)->Apply(MatMulShapes);
BENCHMARK_CAPTURE(BM_MatMulA32B32Prepared, ReferenceKContig, MatMulBenchmarkPath::kReference, true)->Apply(MatMulShapes);
// Resolved production kernel (AVX2/FMA on vector hosts, scalar otherwise).
BENCHMARK_CAPTURE(BM_MatMulA32B32Prepared, ProductionNContig, MatMulBenchmarkPath::kProduction, false)->Apply(MatMulShapes);
BENCHMARK_CAPTURE(BM_MatMulA32B32Prepared, ProductionKContig, MatMulBenchmarkPath::kProduction, true)->Apply(MatMulShapes);
BENCHMARK_CAPTURE(BM_MatMulA32B32Prepared, ScalarKContig, MatMulBenchmarkPath::kScalar, true)->Apply(MatMulShapes);
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
BENCHMARK_CAPTURE(BM_MatMulA32B32Prepared, Avx2NContig, MatMulBenchmarkPath::kAvx2, false)->Apply(MatMulShapes);
BENCHMARK_CAPTURE(BM_MatMulA32B32Prepared, Avx2KContig, MatMulBenchmarkPath::kAvx2, true)->Apply(MatMulShapes);
#endif

} // namespace
