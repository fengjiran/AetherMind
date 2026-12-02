#ifndef AETHERMIND_BASE_BYTE_ADDRESS_RANGE_H
#define AETHERMIND_BASE_BYTE_ADDRESS_RANGE_H

#include "aethermind/base/macros.h"

#include <cstdint>

namespace aethermind {

/// @brief Half-open byte-address interval [begin, end).
struct ByteAddressRange {
    std::uintptr_t begin{};
    std::uintptr_t end{};
};

/// @brief Reports whether two half-open ranges share at least one byte address.
///
/// Each range must satisfy `begin <= end`. Empty ranges never overlap.
///
/// @param lhs First byte-address interval.
/// @param rhs Second byte-address interval.
/// @return True when the intervals intersect.
AM_NODISCARD inline bool ByteRangesOverlap(const ByteAddressRange& lhs,
                                           const ByteAddressRange& rhs) noexcept {
    if (lhs.begin >= lhs.end || rhs.begin >= rhs.end) {
        return false;
    }
    return lhs.begin < rhs.end && rhs.begin < lhs.end;
}

} // namespace aethermind

#endif // AETHERMIND_BASE_BYTE_ADDRESS_RANGE_H
