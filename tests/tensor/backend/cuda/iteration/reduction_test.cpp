#include <minitensor/types.hpp>

#include <array>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "tensor/backend/cuda/iteration/reduction.hpp"
#include "tensor/storage/layout.hpp"

namespace minitensor::test
{
TEST(CudaReductionPlanTest, PartitionsCoordinatesAndPreservesSignedStridesAndOffsets)
{
    const std::array<Shape::size_type, 2> axes{2, 0};
    const detail::cuda::ReductionPlan plan{Shape{2, 3, 4}, detail::Layout{{-12, 4, -1}, 15}, axes};
    EXPECT_EQ(plan.outer_shape(), Shape{3});
    EXPECT_EQ(plan.reduction_shape(), (Shape{2, 4}));
    EXPECT_EQ(plan.outer_layout(), (detail::Layout{{4}, 15}));
    EXPECT_EQ(plan.reduction_layout(), (detail::Layout{{-12, -1}}));
    EXPECT_EQ(plan.output_size(), 3U);
    EXPECT_EQ(plan.reduction_size(), 8U);
}

TEST(CudaReductionPlanTest, DistinguishesEmptyOutputsEmptyReductionsAndScalarCoordinates)
{
    const std::array<Shape::size_type, 1> axis{1};
    const Shape shape{2, 0, 3};
    const detail::cuda::ReductionPlan empty_reduction{shape, detail::Layout::contiguous(shape), axis};
    EXPECT_EQ(empty_reduction.output_size(), 6U);
    EXPECT_EQ(empty_reduction.reduction_size(), 0U);
    const std::array<Shape::size_type, 1> other_axis{2};
    const detail::cuda::ReductionPlan empty_output{shape, detail::Layout::contiguous(shape), other_axis};
    EXPECT_EQ(empty_output.output_size(), 0U);
    EXPECT_EQ(empty_output.reduction_size(), 3U);
    const detail::cuda::ReductionPlan scalar{Shape{}, detail::Layout{{}, 2}, {}};
    EXPECT_EQ(scalar.output_size(), 1U);
    EXPECT_EQ(scalar.reduction_size(), 1U);
    EXPECT_EQ(scalar.outer_layout().offset(), 2);
}

TEST(CudaReductionPlanTest, RejectsInvalidAxesAndLayoutRanks)
{
    const std::array<Shape::size_type, 2> duplicate{0, 0};
    const std::array<Shape::size_type, 1> outside{2};
    EXPECT_THROW((void)detail::cuda::ReductionPlan(Shape{2, 3}, detail::Layout{{3, 1}}, duplicate),
                 std::invalid_argument);
    EXPECT_THROW((void)detail::cuda::ReductionPlan(Shape{2, 3}, detail::Layout{{3, 1}}, outside),
                 std::invalid_argument);
    EXPECT_THROW((void)detail::cuda::ReductionPlan(Shape{2, 3}, detail::Layout{{1}}, {}), std::invalid_argument);
}

TEST(CudaReductionPlanTest, RejectsUnrepresentablePartitionSizes)
{
    const Shape shape{std::numeric_limits<Extent>::max(), 3, 0};
    const std::array<Shape::size_type, 1> axes{2};
    EXPECT_THROW((void)detail::cuda::ReductionPlan(shape, detail::Layout{{0, 0, 1}}, axes), std::overflow_error);
}
} // namespace minitensor::test
