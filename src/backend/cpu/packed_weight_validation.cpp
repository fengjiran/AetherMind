#include "aethermind/backend/cpu/packed_weight_validation.h"
#include "aethermind/backend/cpu/cpu_packed_weight_layout.h"
#include "utils/overflow_check.h"

#include <string>
#include <utility>

namespace aethermind::cpu::detail {
namespace {

/// @brief Computes the storage bytes required by an arbitrary-rank logical
///        weight at the given element width, with sign and overflow checks.
StatusOr<size_t> RequiredPackedBytes(std::span<const int64_t> shape,
                                     size_t element_size,
                                     std::string_view kernel_name) noexcept {
    size_t elements = 1;
    for (const int64_t dimension: shape) {
        if (dimension < 0) {
            return Status::InvalidArgument(std::string(kernel_name) +
                                           " packed shape has a negative dimension");
        }

        if (!std::in_range<size_t>(dimension)) {
            return Status::Overflow(std::string(kernel_name) +
                                    " packed dimensions exceed size_t");
        }

        if (CheckOverflowMul(elements, static_cast<size_t>(dimension), &elements)) {
            return Status::Overflow(std::string(kernel_name) +
                                    " packed element count overflows size_t");
        }
    }

    size_t bytes = 0;
    if (CheckOverflowMul(elements, element_size, &bytes)) {
        return Status::Overflow(std::string(kernel_name) +
                                " packed byte count overflows size_t");
    }
    return bytes;
}

} // namespace

Status ValidateIdentityPackedWeight(const PackedWeightView& packed,
                                    std::span<const int64_t> expected_shape,
                                    std::string_view kernel_name,
                                    DataType expected_dtype) noexcept {
    if (expected_dtype.raw_lanes() != 1 || expected_dtype.bits() == 0) {
        return Status::InvalidArgument(std::string(kernel_name) +
                                       " requires a scalar fixed-width expected dtype");
    }

    if (packed.logical_dtype != expected_dtype ||
        packed.logical_shape.size() != expected_shape.size()) {
        return Status::InvalidArgument(
                std::string(kernel_name) +
                " packed logical metadata does not match the expected weight shape");
    }

    for (size_t i = 0; i < expected_shape.size(); ++i) {
        if (packed.logical_shape[i] != expected_shape[i]) {
            return Status::InvalidArgument(
                    std::string(kernel_name) +
                    " packed logical metadata does not match the expected weight shape");
        }
    }

    if (packed.recipe_layout != kCpuIdentityPackingLayout ||
        packed.recipe_alignment != kCpuIdentityPackingAlignment ||
        packed.alignment < kCpuIdentityPackingAlignment) {
        return Status::InvalidArgument(std::string(kernel_name) +
                                       " requires the cpu_identity packed weight recipe");
    }

    // The descriptor's alignment is a claim; typed consumers also need the
    // actual address to satisfy the identity recipe before binding pointers.
    if (packed.data != nullptr &&
        reinterpret_cast<std::uintptr_t>(packed.data) % kCpuIdentityPackingAlignment != 0) {
        return Status::InvalidArgument(std::string(kernel_name) +
                                       " requires 64-byte-aligned cpu_identity packed data");
    }

    AM_ASSIGN_OR_RETURN(const size_t required_bytes,
                        RequiredPackedBytes(expected_shape,
                                            static_cast<size_t>(expected_dtype.nbytes()),
                                            kernel_name));
    if (packed.nbytes < required_bytes) {
        return Status::InvalidArgument(
                std::string(kernel_name) +
                " packed storage is smaller than its logical weight");
    }
    return Status::Ok();
}

Status ValidateBPanelF32PackedWeight(const PackedWeightView& packed,
                                     std::span<const int64_t> expected_shape,
                                     std::string_view kernel_name) noexcept {
    if (expected_shape.size() != 2 ||
        packed.logical_dtype != DataType::Float32() ||
        packed.logical_shape.size() != expected_shape.size()) {
        return Status::InvalidArgument(
                std::string(kernel_name) +
                " packed logical metadata does not match the expected FP32 matrix");
    }

    for (size_t i = 0; i < expected_shape.size(); ++i) {
        if (expected_shape[i] < 0 || packed.logical_shape[i] != expected_shape[i]) {
            return Status::InvalidArgument(
                    std::string(kernel_name) +
                    " packed logical metadata does not match the expected FP32 matrix");
        }
    }

    if (packed.recipe_layout != kCpuBPanelF32Kc512Nr16Layout ||
        packed.recipe_alignment != kCpuBPanelF32Kc512Nr16Alignment ||
        packed.alignment < kCpuBPanelF32Kc512Nr16Alignment ||
        (packed.data != nullptr &&
         reinterpret_cast<std::uintptr_t>(packed.data) % kCpuBPanelF32Kc512Nr16Alignment != 0)) {
        return Status::InvalidArgument(
                std::string(kernel_name) +
                " requires the cpu_bpanel_f32_kc512_nr16 recipe");
    }

    AM_ASSIGN_OR_RETURN(const size_t required_bytes,
                        cpu::CpuBPanelF32Kc512Nr16PackedByteSize(
                                expected_shape[0], expected_shape[1]));
    if (packed.nbytes != required_bytes || (required_bytes != 0 && packed.data == nullptr)) {
        return Status::InvalidArgument(
                std::string(kernel_name) +
                " packed storage size does not match the padded bpanel layout");
    }
    return Status::Ok();
}

} // namespace aethermind::cpu::detail
