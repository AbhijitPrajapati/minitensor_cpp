#include <minitensor/data.hpp>
#include <minitensor/ops/creation.hpp>
#include <minitensor/random.hpp>
#include <minitensor/tensor.hpp>
#include <minitensor/types.hpp>

#include <array>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "tensor/public/conformance/backend.hpp"
#include "tensor/support/tensor_assertions.hpp"

namespace minitensor::test::conformance
{
using CreationTest = BackendTest;

TEST_F(CreationTest, FullPreservesRequestedSpecification)
{
    const Tensor matrix = make_full(Shape{2, 3}, -2.5F);
    EXPECT_EQ(matrix.shape(), (Shape{2, 3}));
    EXPECT_EQ(matrix.dtype(), DType::Float32);
    EXPECT_EQ(matrix.device(), device());

    const Tensor scalar = make_full(Shape{}, 1.0F);
    EXPECT_TRUE(scalar.shape().is_scalar());
    EXPECT_EQ(scalar.numel(), 1);

    const Tensor empty = make_full(Shape{2, 0, 3}, 1.0F);
    EXPECT_EQ(empty.shape(), (Shape{2, 0, 3}));
    EXPECT_EQ(empty.numel(), 0);

    const Tensor integers = make_full(Shape{2}, std::int64_t{9'007'199'254'740'993}, DType::Int64);
    EXPECT_EQ(integers.shape(), (Shape{2}));
    EXPECT_EQ(integers.dtype(), DType::Int64);
    EXPECT_EQ(to_vector<std::int64_t>(integers),
              (std::vector<std::int64_t>{9'007'199'254'740'993, 9'007'199'254'740'993}));
}

TEST_F(CreationTest, FullAndConstantConveniencesProduceValues)
{
    const std::array<float, 4> full_values{-2.0F, -2.0F, -2.0F, -2.0F};
    const std::array<float, 4> zero_values{};
    const std::array<float, 4> one_values{1.0F, 1.0F, 1.0F, 1.0F};

    expect_tensor_eq(make_full(Shape{2, 2}, -2.0F), full_values);
    expect_tensor_eq(zeros(Shape{2, 2}, options()), zero_values);
    expect_tensor_eq(ones(Shape{2, 2}, options()), one_values);
}

TEST_F(CreationTest, LikeOperationsProduceValuesOnTheInputDevice)
{
    const Tensor input = make_full(Shape{2, 2}, 7.0F);
    const RandomKey key{17};
    const std::array<Tensor, 5> outputs{full_like(input, 2.0F), zeros_like(input), ones_like(input),
                                        uniform_like(input, 3.0F, 3.0F, key), normal_like(input, 4.0F, 0.0F, key)};
    const std::array<float, 5> values{2.0F, 0.0F, 1.0F, 3.0F, 4.0F};
    for (std::size_t index = 0; index < outputs.size(); ++index)
    {
        const Tensor &output = outputs[index];
        EXPECT_EQ(output.shape(), input.shape());
        EXPECT_EQ(output.dtype(), input.dtype());
        EXPECT_EQ(output.device(), device());
        const float value = values[index];
        expect_tensor_eq(output, std::array<float, 4>{value, value, value, value});
    }
}
} // namespace minitensor::test::conformance
