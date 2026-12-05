#include <minitensor/types.hpp>

#include <stdexcept>

#include <gtest/gtest.h>

#include "tensor/core/shape_inference.hpp"

namespace minitensor::test
{
TEST(MatmulShapeTest, PromotesVectorsAndRemovesSyntheticDimensions)
{
    EXPECT_EQ(detail::matmul_output_shape(Shape{3}, Shape{3}), Shape{});
    EXPECT_EQ(detail::matmul_output_shape(Shape{2, 3}, Shape{3}), (Shape{2}));
    EXPECT_EQ(detail::matmul_output_shape(Shape{3}, Shape{3, 4}), (Shape{4}));
    EXPECT_EQ(detail::matmul_output_shape(Shape{2, 3}, Shape{3, 4}), (Shape{2, 4}));
}

TEST(MatmulShapeTest, BroadcastsBatchDimensionsAndHandlesEmptyExtents)
{
    EXPECT_EQ(detail::matmul_output_shape(Shape{2, 1, 3, 4}, Shape{5, 4, 6}), (Shape{2, 5, 3, 6}));
    EXPECT_EQ(detail::matmul_output_shape(Shape{2, 0}, Shape{0, 3}), (Shape{2, 3}));
    EXPECT_EQ(detail::matmul_output_shape(Shape{0, 2, 3}, Shape{1, 3, 4}), (Shape{0, 2, 4}));
}

TEST(MatmulShapeTest, RejectsScalarInputsAndIncompatibleDimensions)
{
    EXPECT_THROW((void)detail::matmul_output_shape(Shape{}, Shape{3}), std::invalid_argument);
    EXPECT_THROW((void)detail::matmul_output_shape(Shape{3}, Shape{}), std::invalid_argument);
    EXPECT_THROW((void)detail::matmul_output_shape(Shape{2, 3}, Shape{4, 5}), std::invalid_argument);
    EXPECT_THROW((void)detail::matmul_output_shape(Shape{2, 3, 4}, Shape{5, 4, 6}), std::invalid_argument);
}
} // namespace minitensor::test
