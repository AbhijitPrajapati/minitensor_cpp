#include <minitensor/ops/creation.hpp>
#include <minitensor/random.hpp>
#include <minitensor/tensor.hpp>
#include <minitensor/types.hpp>

#include <array>

#include <gtest/gtest.h>

namespace minitensor::test
{
TEST(CreationTest, DefaultsToFloat32OnCpu)
{
    const RandomKey key{7};
    const std::array<Tensor, 5> outputs{full(Shape{2}, 1.0F), zeros(Shape{2}), ones(Shape{2}),
                                        uniform(Shape{2}, 0.0F, 1.0F, key), normal(Shape{2}, 0.0F, 1.0F, key)};
    for (const Tensor &output : outputs)
    {
        EXPECT_EQ(output.shape(), (Shape{2}));
        EXPECT_EQ(output.dtype(), DType::Float32);
        EXPECT_EQ(output.device(), Device::cpu());
    }
}

TEST(CreationTest, LikeOperationsInheritSpecificationByDefault)
{
    const RandomKey key{11};
    const Tensor input = full(Shape{2, 3}, 0.0F, TensorOptions{DType::Float32, Device::cpu(4)});

    const std::array<Tensor, 5> outputs{full_like(input, 1.0F), zeros_like(input), ones_like(input),
                                        uniform_like(input, -1.0F, 1.0F, key), normal_like(input, 0.0F, 1.0F, key)};

    for (const Tensor &output : outputs)
    {
        EXPECT_EQ(output.shape(), input.shape());
        EXPECT_EQ(output.dtype(), input.dtype());
        EXPECT_EQ(output.device(), input.device());
    }
}

TEST(CreationTest, LikeOperationsHonorExplicitOptions)
{
    const RandomKey key{13};
    const Tensor input = full(Shape{2, 3}, 0.0F, TensorOptions{DType::Float32, Device::cpu(4)});
    const TensorOptions options{DType::Float32, Device::cpu(2)};

    const std::array<Tensor, 5> outputs{full_like(input, 1.0F, options), zeros_like(input, options),
                                        ones_like(input, options), uniform_like(input, -1.0F, 1.0F, key, options),
                                        normal_like(input, 0.0F, 1.0F, key, options)};

    for (const Tensor &output : outputs)
    {
        EXPECT_EQ(output.shape(), input.shape());
        EXPECT_EQ(output.dtype(), options.dtype);
        EXPECT_EQ(output.device(), options.device);
    }
}
} // namespace minitensor::test
