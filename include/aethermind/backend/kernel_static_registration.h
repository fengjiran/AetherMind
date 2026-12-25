#ifndef AETHERMIND_BACKEND_KERNEL_STATIC_REGISTRATION_H
#define AETHERMIND_BACKEND_KERNEL_STATIC_REGISTRATION_H

#include "aethermind/backend/kernel_registry.h"
#include "aethermind/base/check.h"

#define AM_REGISTER_KERNEL(unique_name, ...)                                                \
    namespace {                                                                             \
    [[maybe_unused]] const bool _am_kernel_reg_##unique_name = []() -> bool {               \
        const auto status = ::aethermind::KernelRegistry::Global().Register(__VA_ARGS__);   \
        AM_CHECK(status.ok(), "Kernel registration failed: {}", status.ToString().c_str()); \
        return true;                                                                        \
    }();                                                                                    \
    }

#endif
