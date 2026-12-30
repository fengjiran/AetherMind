#include "linear_internal.h"

namespace aethermind::cpu::detail {

Status RunLinearF32Ref(const LinearArgs& args) noexcept {
    RunGemmA32B32Ref(MakeLinearGemmArgs(args));
    return Status::Ok();
}

} // namespace aethermind::cpu::detail
