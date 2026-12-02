#include "aethermind/base/byte_address_range.h"

#include <gtest/gtest.h>

namespace {

using aethermind::ByteAddressRange;
using aethermind::ByteRangesOverlap;

TEST(ByteAddressRange, DetectsOverlapInHalfOpenIntervals) {
    EXPECT_TRUE(ByteRangesOverlap(ByteAddressRange{.begin = 100, .end = 110},
                                  ByteAddressRange{.begin = 105, .end = 115}));
    EXPECT_FALSE(ByteRangesOverlap(ByteAddressRange{.begin = 100, .end = 110},
                                   ByteAddressRange{.begin = 110, .end = 120}));
    EXPECT_FALSE(ByteRangesOverlap(ByteAddressRange{.begin = 100, .end = 100},
                                   ByteAddressRange{.begin = 90, .end = 110}));
}

} // namespace
