#include <minitensor/data.hpp>
#include <minitensor/ops/creation.hpp>
#include <minitensor/ops/manipulation.hpp>
#include <minitensor/tensor.hpp>
#include <minitensor/types.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "tensor/public/conformance/backend.hpp"
#include "tensor/support/tensor_assertions.hpp"

namespace minitensor::test::conformance
{
using PermuteTest = BackendTest;
using TransposeTest = BackendTest;
using ContiguousTest = BackendTest;
using ReshapeTest = BackendTest;
using FlattenTest = BackendTest;
using SqueezeTest = BackendTest;
using UnsqueezeTest = BackendTest;
using BroadcastToTest = BackendTest;
using ConcatenateTest = BackendTest;
using SliceTest = BackendTest;
using SelectTest = BackendTest;
using GatherTest = BackendTest;

TEST_F(PermuteTest, InfersShapeAndPreservesLogicalValues)
{
    const std::array<float, 6> values{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const Tensor matrix = make_tensor(values, Shape{2, 3});
    const Tensor result = permute(matrix, {-1, 0});
    const std::array<float, 6> expected{1.0F, 4.0F, 2.0F, 5.0F, 3.0F, 6.0F};

    EXPECT_EQ(result.shape(), (Shape{3, 2}));
    EXPECT_EQ(result.dtype(), matrix.dtype());
    EXPECT_EQ(result.device(), matrix.device());
    expect_tensor_eq(result, expected);
}

TEST_F(PermuteTest, SupportsScalars)
{
    const Tensor scalar = make_full(Shape{}, 2.0F);
    EXPECT_TRUE(permute(scalar, std::span<const Axis>{}).shape().is_scalar());
}

TEST_F(PermuteTest, ValidatesPermutation)
{
    const Tensor matrix = make_full(Shape{2, 3}, 1.0F);
    EXPECT_THROW((void)permute(matrix, {0}), std::invalid_argument);
    EXPECT_THROW((void)permute(matrix, {0, 0}), std::invalid_argument);
    EXPECT_THROW((void)permute(matrix, {0, 2}), std::out_of_range);
}

TEST_F(TransposeTest, SupportsDefaultAndSelectedAxes)
{
    const Tensor volume = make_full(Shape{2, 3, 4}, 1.0F);
    EXPECT_EQ(transpose(volume).shape(), (Shape{4, 3, 2}));
    EXPECT_EQ(transpose(volume, 0, -1).shape(), (Shape{4, 3, 2}));
    EXPECT_EQ(transpose(volume, 1, 1).shape(), volume.shape());

    const Tensor scalar = make_full(Shape{}, 1.0F);
    EXPECT_TRUE(transpose(scalar).shape().is_scalar());
    EXPECT_THROW((void)transpose(volume, 0, 3), std::out_of_range);
}

TEST_F(ContiguousTest, CopiesOnlyWhenLogicalLayoutRequiresIt)
{
    const std::array<float, 6> values{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const Tensor permuted = transpose(make_tensor(values, Shape{2, 3}));
    const std::array<float, 6> expected{1.0F, 4.0F, 2.0F, 5.0F, 3.0F, 6.0F};

    const Tensor result = contiguous(permuted);
    EXPECT_EQ(result.shape(), permuted.shape());
    expect_tensor_eq(result, expected);
}

TEST_F(ContiguousTest, CopiesIntegralStorage)
{
    const Tensor input = make_tensor<std::int64_t>({1, 2, 3, 4, 5, 6}, Shape{2, 3});
    const Tensor result = contiguous(transpose(input));
    const std::array<std::int64_t, 6> expected{1, 4, 2, 5, 3, 6};

    expect_tensor_eq(result, expected);
}

TEST_F(ReshapeTest, PreservesLogicalOrderForContiguousAndStridedInputs)
{
    const std::array<float, 6> values{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const Tensor matrix = make_tensor(values, Shape{2, 3});
    const Tensor contiguous_result = reshape(matrix, Shape{3, 2});
    EXPECT_EQ(contiguous_result.shape(), (Shape{3, 2}));
    expect_tensor_eq(contiguous_result, values);

    const Tensor permuted = transpose(matrix);
    const Tensor strided_result = reshape(permuted, Shape{2, 3});
    const std::array<float, 6> expected{1.0F, 4.0F, 2.0F, 5.0F, 3.0F, 6.0F};
    expect_tensor_eq(strided_result, expected);

    EXPECT_EQ(reshape(make_full(Shape{}, 1.0F), Shape{1}).shape(), (Shape{1}));
    EXPECT_EQ(reshape(make_full(Shape{2, 0, 3}, 1.0F), Shape{0, 6}).shape(), (Shape{0, 6}));
    EXPECT_THROW((void)reshape(matrix, Shape{5}), std::invalid_argument);
}

TEST_F(FlattenTest, NormalizesAndValidatesAxisRanges)
{
    const Tensor volume = make_full(Shape{2, 3, 4}, 1.0F);
    EXPECT_EQ(flatten(volume).shape(), (Shape{24}));
    EXPECT_EQ(flatten(volume, 1).shape(), (Shape{2, 12}));
    EXPECT_EQ(flatten(volume, -2, -1).shape(), (Shape{2, 12}));
    EXPECT_EQ(flatten(volume, 1, 1).shape(), volume.shape());
    EXPECT_EQ(flatten(make_full(Shape{}, 1.0F)).shape(), (Shape{1}));
    EXPECT_EQ(flatten(make_full(Shape{2, 0, 3}, 1.0F)).shape(), (Shape{0}));

    EXPECT_THROW((void)flatten(volume, 2, 1), std::invalid_argument);
    EXPECT_THROW((void)flatten(volume, 0, 3), std::out_of_range);
}

TEST_F(SqueezeTest, RemovesRequestedSingletonDimensions)
{
    const Tensor input = make_full(Shape{1, 2, 1, 3}, 1.0F);
    EXPECT_EQ(squeeze(input).shape(), (Shape{2, 3}));
    EXPECT_EQ(squeeze(input, 0).shape(), (Shape{2, 1, 3}));
    EXPECT_EQ(squeeze(input, {0, -2}).shape(), (Shape{2, 3}));
    EXPECT_EQ(squeeze(input, std::span<const Axis>{}).shape(), input.shape());

    EXPECT_THROW((void)squeeze(input, 1), std::invalid_argument);
    EXPECT_THROW((void)squeeze(input, {0, -4}), std::invalid_argument);
}

TEST_F(UnsqueezeTest, InsertsSingletonDimensions)
{
    const Tensor matrix = make_full(Shape{2, 3}, 1.0F);
    EXPECT_EQ(unsqueeze(matrix, 0).shape(), (Shape{1, 2, 3}));
    EXPECT_EQ(unsqueeze(matrix, -1).shape(), (Shape{2, 3, 1}));
    EXPECT_EQ(unsqueeze(make_full(Shape{}, 1.0F), 0).shape(), (Shape{1}));
    EXPECT_THROW((void)unsqueeze(matrix, 3), std::out_of_range);
}

TEST_F(BroadcastToTest, ExpandsSingletonAndLeadingDimensions)
{
    const std::array<float, 3> values{7.0F, 8.0F, 9.0F};
    const Tensor row = make_tensor(values, Shape{1, 3});
    const Tensor result = broadcast_to(row, Shape{2, 3});
    const std::array<float, 6> expected{7.0F, 8.0F, 9.0F, 7.0F, 8.0F, 9.0F};

    EXPECT_EQ(result.shape(), (Shape{2, 3}));
    expect_tensor_eq(result, expected);
    EXPECT_EQ(broadcast_to(make_full(Shape{}, 1.0F), Shape{2, 3}).shape(), (Shape{2, 3}));

    EXPECT_THROW((void)broadcast_to(row, Shape{2, 2}), std::invalid_argument);
    EXPECT_THROW((void)broadcast_to(row, Shape{3}), std::invalid_argument);
}

TEST_F(ConcatenateTest, JoinsInputsInLogicalOrder)
{
    const Tensor first = make_tensor({1.0F, 4.0F}, Shape{2, 1});
    const Tensor empty = make_tensor(std::span<const float>{}, Shape{2, 0});
    const Tensor second = make_tensor({2.0F, 3.0F, 5.0F, 6.0F}, Shape{2, 2});
    const std::array<Tensor, 3> inputs{first, empty, second};
    const Tensor result = concatenate(inputs, -1);
    const std::array<float, 6> expected{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};

    EXPECT_EQ(result.shape(), (Shape{2, 3}));
    expect_tensor_eq(result, expected);
    expect_tensor_eq(concatenate({second}), std::array<float, 4>{2.0F, 3.0F, 5.0F, 6.0F});
}

TEST_F(ConcatenateTest, ValidatesInputs)
{
    EXPECT_THROW((void)concatenate(std::span<const Tensor>{}), std::invalid_argument);

    const Tensor scalar = make_full(Shape{}, 1.0F);
    EXPECT_THROW((void)concatenate({scalar, scalar}), std::out_of_range);

    const Tensor matrix = make_full(Shape{2, 3}, 1.0F);
    EXPECT_THROW((void)concatenate({matrix, make_full(Shape{3, 3}, 1.0F)}, 1), std::invalid_argument);
    EXPECT_THROW((void)concatenate({matrix, make_full(Shape{2, 3, 1}, 1.0F)}, 1), std::invalid_argument);
    EXPECT_THROW((void)concatenate({matrix, full(Shape{2, 3}, 1.0F, TensorOptions{DType::Float32, device(1)})}, 1),
                 std::invalid_argument);
}

TEST_F(ConcatenateTest, RejectsExtentOverflow)
{
    const Extent maximum = std::numeric_limits<Extent>::max();
    const Tensor lhs = make_full(Shape{1, maximum}, 0.0F);
    const Tensor rhs = make_full(Shape{1, 1}, 0.0F);
    EXPECT_THROW((void)concatenate({lhs, rhs}, 1), std::overflow_error);
}

TEST_F(SliceTest, SupportsStridesClippingAndReverseTraversal)
{
    const std::array<float, 6> values{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const Tensor matrix = make_tensor(values, Shape{2, 3});

    const std::array<float, 4> strided{1.0F, 3.0F, 4.0F, 6.0F};
    expect_tensor_eq(slice(matrix, 1, -100, 100, 2), strided);

    const std::array<float, 6> reversed{3.0F, 2.0F, 1.0F, 6.0F, 5.0F, 4.0F};
    expect_tensor_eq(slice(matrix, -1, std::nullopt, std::nullopt, -1), reversed);

    EXPECT_EQ(slice(matrix, 1, 2, 1).shape(), (Shape{2, 0}));
    EXPECT_THROW((void)slice(matrix, 0, std::nullopt, std::nullopt, 0), std::invalid_argument);
    EXPECT_THROW((void)slice(matrix, 2), std::out_of_range);
}

TEST_F(SelectTest, RemovesAnAxisAndSupportsNegativeIndices)
{
    const Tensor input =
        make_tensor({1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F, 9.0F, 10.0F, 11.0F, 12.0F}, Shape{2, 3, 2});

    const Tensor middle = select(input, 1, 1);
    EXPECT_EQ(middle.shape(), (Shape{2, 2}));
    expect_tensor_eq(middle, std::array<float, 4>{3.0F, 4.0F, 9.0F, 10.0F});

    const Tensor last = select(input, -2, -1);
    expect_tensor_eq(last, std::array<float, 4>{5.0F, 6.0F, 11.0F, 12.0F});
    EXPECT_FLOAT_EQ(item(select(make_tensor({2.0F, 3.0F}, Shape{2}), 0, 1)), 3.0F);
}

TEST_F(SelectTest, ValidatesAxisAndIndex)
{
    const Tensor input = make_full(Shape{2, 3}, 1.0F);
    EXPECT_THROW((void)select(input, 2, 0), std::out_of_range);
    EXPECT_THROW((void)select(input, 1, 3), std::out_of_range);
    EXPECT_THROW((void)select(input, 1, -4), std::out_of_range);
    EXPECT_THROW((void)select(make_full(Shape{2, 0}, 1.0F), 1, 0), std::out_of_range);
}

TEST_F(GatherTest, GathersStridedIntegralValuesAlongNormalizedAxis)
{
    const Tensor source = transpose(make_tensor<std::int64_t>({1, 4, 2, 5, 3, 6}, Shape{3, 2}));
    const Tensor indices = transpose(make_tensor<std::int64_t>({2, 1, 0, 1}, Shape{2, 2}));
    const Tensor result = gather(source, -1, indices);

    EXPECT_EQ(result.shape(), (Shape{2, 2}));
    EXPECT_EQ(result.dtype(), DType::Int64);
    EXPECT_EQ(to_vector<std::int64_t>(result), (std::vector<std::int64_t>{3, 1, 5, 5}));
}

TEST_F(GatherTest, ValidatesStaticAndRuntimeInputs)
{
    const Tensor source = make_full(Shape{2, 3}, 1.0F);
    const Tensor indices = make_tensor<std::int64_t>({0, 1}, Shape{2, 1});

    EXPECT_THROW((void)gather(source, 2, indices), std::out_of_range);
    EXPECT_THROW((void)gather(source, 1, make_full(Shape{2, 1}, 0.0F)), std::invalid_argument);
    EXPECT_THROW((void)gather(source, 1, make_tensor<std::int64_t>({0, 1}, Shape{2})), std::invalid_argument);
    EXPECT_THROW((void)gather(source, 1, make_tensor<std::int64_t>({0, 0, 0}, Shape{3, 1})), std::invalid_argument);

    const Tensor out_of_bounds = gather(source, 1, make_tensor<std::int64_t>({0, 3}, Shape{2, 1}));
    EXPECT_THROW((void)to_vector(out_of_bounds), std::out_of_range);
}
} // namespace minitensor::test::conformance
