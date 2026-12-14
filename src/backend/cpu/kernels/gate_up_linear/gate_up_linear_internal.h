#ifndef AETHERMIND_BACKEND_CPU_KERNELS_GATE_UP_LINEAR_GATE_UP_LINEAR_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_GATE_UP_LINEAR_GATE_UP_LINEAR_INTERNAL_H

#include "aethermind/base/status.h"
#include "aethermind/dtypes/data_type.h"
#include "backend/cpu/kernels/gemm/gemm_internal.h"
#include "backend/cpu/kernels/linear/linear_internal.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace aethermind::cpu::detail {

/// @brief Immutable split sizes derived from GateUpLinearParams.
struct GateUpLinearF32KernelMetadata {
    int64_t gate_out_features{};
    int64_t up_out_features{};
};

/// @brief Pre-validated arguments for the scalar packed FP32 Gate-Up projection.
///
/// `gate_weight` and `up_weight` reference the Gate and Up row ranges of the
/// identity-packed `[gate_out_features + up_out_features, in_features]`
/// artifact. Activation and multiplication remain separate semantic nodes.
struct GateUpLinearA32W32KernelArgs {
    const float* input{};
    const float* gate_weight{};
    const float* up_weight{};
    float* gate{};
    float* up{};
    int64_t row_count{};
    int64_t in_features{};
    int64_t gate_out_features{};
    int64_t up_out_features{};
    int64_t input_row_stride{};
    int64_t input_col_stride{1};
    int64_t gate_row_stride{};
    int64_t gate_col_stride{1};
    int64_t up_row_stride{};
    int64_t up_col_stride{1};
};

/// @brief Prepared FP32 Gate-Up args with one binding-time Linear driver per projection.
struct GateUpLinearA32W32BoundArgs {
    GateUpLinearA32W32KernelArgs linear{};
    std::array<LinearA32W32Driver, 2> drivers{};
};

/// @brief Executes the compute-ready scalar FP32 Gate-Up projection.
Status RunGateUpLinearF32Reference(const GateUpLinearA32W32KernelArgs& args) noexcept;

/// @brief Pre-validated arguments for the scalar packed W16 Gate-Up projection.
///
/// Weight pointers reference the Gate and Up byte ranges of the
/// identity-packed `[gate_out_features + up_out_features, in_features]`
/// artifact; strides are element strides and the payload is byte-addressed.
struct GateUpLinearA32W16KernelArgs {
    const float* input{};
    const std::byte* gate_weight{};
    const std::byte* up_weight{};
    DataType weight_dtype{};
    float* gate{};
    float* up{};
    int64_t row_count{};
    int64_t in_features{};
    int64_t gate_out_features{};
    int64_t up_out_features{};
    int64_t input_row_stride{};
    int64_t input_col_stride{1};
    int64_t gate_row_stride{};
    int64_t gate_col_stride{1};
    int64_t up_row_stride{};
    int64_t up_col_stride{1};
};

/// @brief Executes the compute-ready scalar W16 Gate-Up projection with FP32
///        accumulation, delegating each slice to the W16 Linear reference.
Status RunGateUpLinearF32W16Reference(const GateUpLinearA32W16KernelArgs& args) noexcept;

/// @brief Prepared bpanel args for Gate and Up output slices.
struct GateUpLinearA32W32PackedBKernelArgs {
    PackedGemmF32Args gate{};
    PackedGemmF32Args up{};
};

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
Status RunGateUpLinearF32PackedB(const GateUpLinearA32W32PackedBKernelArgs& args) noexcept;
#endif

/// @brief Uses the shared Linear optimized driver and its compatible fallback.
Status RunGateUpLinearF32Scalar(const GateUpLinearA32W32KernelArgs& args) noexcept;
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
/// @brief Runs the Gate and Up projections through their bound Linear drivers.
Status RunGateUpLinearF32Bound(const GateUpLinearA32W32BoundArgs& args) noexcept;
#endif
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
/// @brief Uses the shared Linear optimized driver and its compatible fallback.
Status RunGateUpLinearF32Bf16Avx2Fma(const GateUpLinearA32W16KernelArgs& args) noexcept;
#endif
#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
/// @brief Uses the shared Linear optimized driver and its compatible fallback.
Status RunGateUpLinearF32F16Avx2Fma(const GateUpLinearA32W16KernelArgs& args) noexcept;
#endif

} // namespace aethermind::cpu::detail

#endif // AETHERMIND_BACKEND_CPU_KERNELS_GATE_UP_LINEAR_GATE_UP_LINEAR_INTERNAL_H
