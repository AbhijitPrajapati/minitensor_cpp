#include <minitensor/data.hpp>
#include <minitensor/ops/creation.hpp>
#include <minitensor/random.hpp>
#include <minitensor/types.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "tensor/public/conformance/backend.hpp"

namespace minitensor::test::conformance
{
using RandomTest = BackendTest;

using Sampler = Tensor (*)(Shape, float, float, RandomKey, TensorOptions);

class KeyedSamplingTest : public BackendTest, public testing::WithParamInterface<Sampler>
{
};

TEST_P(KeyedSamplingTest, KeysDetermineSamples)
{
    const auto [first_key, second_key] = split(RandomKey{71});
    const Sampler sample = GetParam();
    const Tensor first = sample(Shape{32}, -3.0F, 4.0F, first_key, options());
    const Tensor repeated = sample(Shape{32}, -3.0F, 4.0F, first_key, options());
    const Tensor distinct = sample(Shape{32}, -3.0F, 4.0F, second_key, options());

    const std::vector<float> first_values = to_vector(first);
    EXPECT_EQ(first_values, to_vector(repeated));
    EXPECT_NE(first_values, to_vector(distinct));
}

INSTANTIATE_TEST_SUITE_P(Distributions, KeyedSamplingTest, testing::Values(&uniform, &normal),
                         [](const testing::TestParamInfo<Sampler> &info) {
                             return info.param == &uniform ? "Uniform" : "Normal";
                         });

TEST_F(RandomTest, UniformPreservesHalfOpenBoundsForOrdinaryNarrowAndExtremeRanges)
{
    const auto ordinary = to_vector(uniform(Shape{32}, -3.0F, 4.0F, RandomKey{73}, options()));
    EXPECT_TRUE(std::ranges::all_of(ordinary, [](float value) { return value >= -3.0F && value < 4.0F; }));

    const float low = 1.0F;
    const float high = std::nextafter(low, 2.0F);
    EXPECT_EQ(to_vector(uniform(Shape{1003}, low, high, RandomKey{201}, options())), std::vector<float>(1003, low));

    const float limit = std::numeric_limits<float>::max();
    const auto wide = to_vector(uniform(Shape{1003}, -limit, limit, RandomKey{202}, options()));
    EXPECT_TRUE(std::ranges::all_of(
        wide, [limit](float value) { return std::isfinite(value) && value >= -limit && value < limit; }));
}

TEST_F(RandomTest, NormalValuesHaveReasonableFiniteMoments)
{
    const std::vector<float> values = to_vector(normal(Shape{2048}, 1.5F, 0.75F, RandomKey{79}, options()));

    double sum = 0.0;
    double squared_sum = 0.0;
    for (const float value : values)
    {
        ASSERT_TRUE(std::isfinite(value));
        sum += value;
        squared_sum += static_cast<double>(value) * value;
    }
    const double mean = sum / values.size();
    const double variance = squared_sum / values.size() - mean * mean;

    EXPECT_NEAR(mean, 1.5, 0.1);
    EXPECT_NEAR(std::sqrt(variance), 0.75, 0.1);
}

TEST_F(RandomTest, SupportsDegenerateAndEmptyDistributions)
{
    const RandomKey key{81};
    EXPECT_FLOAT_EQ(item(uniform(Shape{}, 3.0F, 3.0F, key, options())), 3.0F);
    EXPECT_FLOAT_EQ(item(normal(Shape{}, -2.0F, 0.0F, key, options())), -2.0F);
    EXPECT_TRUE(to_vector(uniform(Shape{0}, 0.0F, 1.0F, key, options())).empty());
    EXPECT_TRUE(to_vector(normal(Shape{2, 0}, 0.0F, 1.0F, key, options())).empty());
}

TEST_F(RandomTest, RejectsInvalidDistributionParameters)
{
    const RandomKey key{83};
    EXPECT_THROW((void)uniform(Shape{1}, 2.0F, 1.0F, key, options()), std::invalid_argument);
    EXPECT_THROW((void)uniform(Shape{1}, 0.0F, std::numeric_limits<float>::infinity(), key, options()),
                 std::invalid_argument);
    EXPECT_THROW((void)normal(Shape{1}, 0.0F, -1.0F, key, options()), std::invalid_argument);
    EXPECT_THROW((void)normal(Shape{1}, std::numeric_limits<float>::quiet_NaN(), 1.0F, key, options()),
                 std::invalid_argument);

    const TensorOptions integral_options{DType::Int64, device()};
    EXPECT_THROW((void)uniform(Shape{1}, 0.0F, 1.0F, key, integral_options), std::invalid_argument);
    EXPECT_THROW((void)normal(Shape{1}, 0.0F, 1.0F, key, integral_options), std::invalid_argument);
}
} // namespace minitensor::test::conformance
