#include <minitensor/evaluation.hpp>
#include <minitensor/ops/creation.hpp>
#include <minitensor/tensor.hpp>
#include <minitensor/types.hpp>

#include <span>
#include <stdexcept>

#include <gtest/gtest.h>

namespace minitensor::test
{
TEST(EvaluationTest, AcceptsNoRoots)
{
    EXPECT_NO_THROW(eval(std::span<const Tensor>{}));
}

TEST(EvaluationTest, ReportsUnavailableDevices)
{
    const Tensor unsupported = full(Shape{1}, 1.0F, TensorOptions{DType::Float32, Device::cpu(1)});
    EXPECT_THROW(eval(unsupported), std::runtime_error);
}
} // namespace minitensor::test
