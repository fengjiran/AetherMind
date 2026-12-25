#include "aethermind/base/byte_address_range.h"

#include <gtest/gtest.h>

namespace {

using aethermind::ByteAddrRange;
using aethermind::ByteRangesOverlap;

TEST(ByteAddressRange, DetectsOverlapInHalfOpenIntervals) {
    EXPECT_TRUE(ByteRangesOverlap(ByteAddrRange{.begin = 100, .end = 110},
                                  ByteAddrRange{.begin = 105, .end = 115}));
    EXPECT_FALSE(ByteRangesOverlap(ByteAddrRange{.begin = 100, .end = 110},
                                   ByteAddrRange{.begin = 110, .end = 120}));
    EXPECT_FALSE(ByteRangesOverlap(ByteAddrRange{.begin = 100, .end = 100},
                                   ByteAddrRange{.begin = 90, .end = 110}));
}

} // namespace
