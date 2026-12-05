#include <minitensor/random.hpp>

#include <gtest/gtest.h>

namespace minitensor::test
{
TEST(RandomKeyTest, DerivationIsDeterministicAndDistinct)
{
    const RandomKey key{67};
    const auto first_split = split(key);
    const auto second_split = split(key);

    EXPECT_EQ(first_split, second_split);
    EXPECT_NE(first_split[0], first_split[1]);
    EXPECT_EQ(fold_in(key, 3), fold_in(key, 3));
    EXPECT_NE(fold_in(key, 3), fold_in(key, 4));
}
} // namespace minitensor::test
