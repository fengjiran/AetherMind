#include "linear_internal.h"

namespace aethermind::cpu::detail {

Status RunLinearF32Scalar(const LinearArgs& args) noexcept {
    RunGemmA32B32Scalar(MakeLinearGemmArgs(args));
    return Status::Ok();
}

} // namespace aethermind::cpu::detail
