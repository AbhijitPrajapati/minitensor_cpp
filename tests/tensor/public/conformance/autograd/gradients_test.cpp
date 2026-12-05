#include <minitensor/autograd.hpp>
#include <minitensor/data.hpp>
#include <minitensor/ops/creation.hpp>
#include <minitensor/ops/elementwise.hpp>
#include <minitensor/ops/manipulation.hpp>
#include <minitensor/ops/reduction.hpp>
#include <minitensor/tensor.hpp>
#include <minitensor/types.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "tensor/public/conformance/backend.hpp"
#include "tensor/support/tensor_assertions.hpp"

namespace minitensor::test::conformance
{
using AutogradTest = BackendTest;

TEST_F(AutogradTest, ReturnsCotangentsInRequestedOrderIncludingDisconnectedInputs)
{
    const Tensor x = make_tensor({2.0F, 3.0F}, Shape{2});
    const Tensor disconnected = make_full(Shape{2}, 5.0F);
    const std::array<Tensor, 3> inputs{disconnected, x, x};
    const std::vector<Tensor> gradients = grad(sum(x * x), inputs);

    ASSERT_EQ(gradients.size(), inputs.size());
    const std::array<float, 2> zero{};
    const std::array<float, 2> expected{4.0F, 6.0F};
    expect_tensor_eq(gradients[0], zero);
    expect_tensor_eq(gradients[1], expected);
    expect_tensor_eq(gradients[2], expected);
}

TEST_F(AutogradTest, ReturnsTheSeedWhenTheOutputIsTheTarget)
{
    const Tensor output = make_full(Shape{2}, 4.0F);
    const Tensor seed = make_tensor({1.5F, -2.0F}, Shape{2});
    const std::vector<Tensor> result = vjp(output, output, seed);

    ASSERT_EQ(result.size(), 1);
    const std::array<float, 2> expected{1.5F, -2.0F};
    expect_tensor_eq(result.front(), expected);
}

TEST_F(AutogradTest, SupportsSecondDerivativesOfCompositeGraphs)
{
    const Tensor x = make_tensor({3.0F}, Shape{});
    const Tensor cubic = x * x * x;
    const Tensor first = grad(cubic, x).front();
    const Tensor second = grad(first, x).front();

    EXPECT_FLOAT_EQ(item(first), 27.0F);
    EXPECT_FLOAT_EQ(item(second), 18.0F);
}

TEST_F(AutogradTest, SupportsSecondDerivativesThroughUnaryRules)
{
    const Tensor x = make_tensor({1.0F, 2.0F}, Shape{2});
    const Tensor first = grad(sum(exp(x)), x).front();
    const Tensor second = grad(sum(first), x).front();
    const std::array<float, 2> expected{std::exp(1.0F), std::exp(2.0F)};

    expect_tensor_near(first, expected);
    expect_tensor_near(second, expected);
}

TEST_F(AutogradTest, ValidatesOutputCotangents)
{
    const Tensor input = make_full(Shape{2, 3}, 1.0F);
    const Tensor output = transpose(input);

    EXPECT_THROW((void)vjp(output, input, make_full(Shape{1}, 1.0F)), std::invalid_argument);
    EXPECT_THROW((void)vjp(output, input, full(output.shape(), 1.0F, TensorOptions{DType::Float32, device(1)})),
                 std::invalid_argument);
}

TEST_F(AutogradTest, GradRequiresAScalarOutput)
{
    const Tensor input = make_full(Shape{2}, 1.0F);
    EXPECT_THROW((void)grad(input, input), std::invalid_argument);
}

TEST_F(AutogradTest, RejectsNonFloatingOutputsCotangentsAndTargets)
{
    const Tensor floating = make_full(Shape{}, 1.0F);
    const Tensor integral = full(Shape{}, std::int64_t{1}, TensorOptions{DType::Int64, device()});

    EXPECT_THROW((void)grad(integral, integral), std::invalid_argument);
    EXPECT_THROW((void)vjp(integral, integral, integral), std::invalid_argument);
    EXPECT_THROW((void)vjp(floating, floating, integral), std::invalid_argument);
    EXPECT_THROW((void)vjp(floating, integral, floating), std::invalid_argument);
}
} // namespace minitensor::test::conformance
