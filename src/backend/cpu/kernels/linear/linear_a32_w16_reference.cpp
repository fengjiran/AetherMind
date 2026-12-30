#include "aethermind/dtypes/bfloat16.h"
#include "aethermind/dtypes/half.h"
#include "linear_internal.h"

#include <cstdint>
#include <cstring>

namespace aethermind::cpu::detail {
namespace {

template<bool Bfloat>
float LoadW16(const std::byte* data) noexcept {
    uint16_t bits = 0;
    std::memcpy(&bits, data, sizeof(bits));
    if constexpr (Bfloat) {
        return BFloat16(bits, BFloat16::from_bits());
    } else {
        return Half(bits, Half::from_bits());
    }
}

template<bool Bfloat>
Status RunLinearF32W16RefImpl(const LinearArgs& args) noexcept {
    if (args.row_count == 0 || args.out_features == 0) {
        return Status::Ok();
    }

    auto* const output = reinterpret_cast<float*>(args.output);
    if (args.in_features == 0) {
        for (int64_t row = 0; row < args.row_count; ++row) {
            float* const output_row = output + row * args.output_row_stride;
            for (int64_t col = 0; col < args.out_features; ++col) {
                output_row[col * args.output_col_stride] = 0.0F;
            }
        }
        return Status::Ok();
    }

    const auto* const input = reinterpret_cast<const float*>(args.input);
    for (int64_t row = 0; row < args.row_count; ++row) {
        const float* const input_row = input + row * args.input_row_stride;
        float* const output_row = output + row * args.output_row_stride;
        for (int64_t col = 0; col < args.out_features; ++col) {
            const std::byte* const weight_row =
                    args.weight +
                    static_cast<size_t>(col * args.weight_row_stride) * sizeof(uint16_t);
            float sum = 0.0F;
            for (int64_t k = 0; k < args.in_features; ++k) {
                const std::byte* const weight_element =
                        weight_row +
                        static_cast<size_t>(k * args.weight_col_stride) * sizeof(uint16_t);
                sum += input_row[k * args.input_col_stride] *
                       LoadW16<Bfloat>(weight_element);
            }
            output_row[col * args.output_col_stride] = sum;
        }
    }
    return Status::Ok();
}

} // namespace

Status RunLinearF32F16Ref(const LinearArgs& args) noexcept {
    return RunLinearF32W16RefImpl<false>(args);
}

Status RunLinearF32Bf16Ref(const LinearArgs& args) noexcept {
    return RunLinearF32W16RefImpl<true>(args);
}

} // namespace aethermind::cpu::detail
