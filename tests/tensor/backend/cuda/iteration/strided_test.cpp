#include <minitensor/types.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "tensor/backend/cuda/iteration/strided.cuh"
#include "tensor/storage/layout.hpp"

namespace minitensor::test
{
TEST(CudaStridedPlanTest, CoalescesOnlyDimensionsCompatibleWithEveryOperand)
{
    const std::array<detail::Layout, 3> layouts{detail::Layout{{12, 99, 4, 1}, 1}, detail::Layout{{0, 77, 4, 1}},
                                                detail::Layout{{-12, 33, -4, -1}, 23}};
    const detail::cuda::StridedPlan plan{Shape{2, 1, 3, 4}, layouts};

    EXPECT_EQ(plan.numel(), 24U);
    ASSERT_EQ(plan.rank(), 2U);
    EXPECT_EQ(plan.offsets(), (std::array<std::int64_t, 3>{1, 0, 23}));
    EXPECT_EQ((std::vector<std::int64_t>(plan.extents().begin(), plan.extents().end())),
              (std::vector<std::int64_t>{2, 12}));
    EXPECT_EQ((std::vector<std::int64_t>(plan.strides(0).begin(), plan.strides(0).end())),
              (std::vector<std::int64_t>{12, 1}));
    EXPECT_EQ((std::vector<std::int64_t>(plan.strides(1).begin(), plan.strides(1).end())),
              (std::vector<std::int64_t>{0, 1}));
    EXPECT_EQ((std::vector<std::int64_t>(plan.strides(2).begin(), plan.strides(2).end())),
              (std::vector<std::int64_t>{-12, -1}));

    // Decode the simplified geometry and compare against the original affine maps.
    for (std::size_t linear = 0; linear < plan.numel(); ++linear)
    {
        auto offsets = plan.offsets();
        auto remainder = linear;
        for (std::size_t axis = plan.rank(); axis > 0;)
        {
            --axis;
            const auto extent = static_cast<std::size_t>(plan.extents()[axis]);
            const auto coordinate = static_cast<std::int64_t>(remainder % extent);
            remainder /= extent;
            for (std::size_t operand = 0; operand < offsets.size(); ++operand)
            {
                offsets[operand] += coordinate * plan.strides(operand)[axis];
            }
        }
        EXPECT_EQ(offsets[0], 1 + static_cast<std::int64_t>(linear));
        EXPECT_EQ(offsets[1], static_cast<std::int64_t>(linear % 12));
        EXPECT_EQ(offsets[2], 23 - static_cast<std::int64_t>(linear));
    }
}

TEST(CudaStridedPlanTest, CoalescesCompatibleOuterDimensionsWithoutReorderingAxes)
{
    const detail::cuda::StridedPlan plan{Shape{2, 3, 4}, std::array<detail::Layout, 1>{detail::Layout{{24, 8, 1}}}};

    EXPECT_EQ(plan.rank(), 2U);
    EXPECT_EQ((std::vector<std::int64_t>(plan.extents().begin(), plan.extents().end())),
              (std::vector<std::int64_t>{6, 4}));
    EXPECT_EQ((std::vector<std::int64_t>(plan.strides(0).begin(), plan.strides(0).end())),
              (std::vector<std::int64_t>{8, 1}));
}

TEST(CudaStridedPlanTest, FullyCoalescesReversedAndBroadcastLayouts)
{
    const std::array<detail::Layout, 2> layouts{detail::Layout{{-3, 99, -1}, 5}, detail::Layout{{0, 7, 0}, 2}};
    const detail::cuda::StridedPlan plan{Shape{2, 1, 3}, layouts};

    EXPECT_EQ(plan.numel(), 6U);
    EXPECT_EQ(plan.rank(), 1U);
    EXPECT_EQ(plan.offsets(), (std::array<std::int64_t, 2>{5, 2}));
    EXPECT_EQ(plan.extents()[0], 6);
    EXPECT_EQ(plan.strides(0)[0], -1);
    EXPECT_EQ(plan.strides(1)[0], 0);
}

TEST(CudaStridedPlanTest, DistinguishesScalarSingletonAndEmptyShapes)
{
    for (const Shape &shape : {Shape{}, Shape{1, 1}, Shape{2, 0, 3}})
    {
        const detail::cuda::StridedPlan plan{shape,
                                             std::array<detail::Layout, 1>{detail::Layout::contiguous(shape, 9)}};

        EXPECT_EQ(plan.numel(), shape.numel());
        EXPECT_EQ(plan.rank(), 0U);
        EXPECT_EQ(plan.offsets()[0], 9);
        EXPECT_TRUE(plan.extents().empty());
        EXPECT_TRUE(plan.strides(0).empty());
    }
}

TEST(CudaStridedPlanTest, KeepsDimensionsSeparateWhenTheirProductExceedsSignedMetadataRange)
{
    const auto maximum = std::numeric_limits<Extent>::max();
    const detail::cuda::StridedPlan plan{Shape{maximum, 2}, std::array<detail::Layout, 1>{detail::Layout{{0, 0}}}};

    EXPECT_EQ(plan.rank(), 2U);
    EXPECT_EQ((std::vector<std::int64_t>(plan.extents().begin(), plan.extents().end())),
              (std::vector<std::int64_t>{maximum, 2}));
    EXPECT_EQ((std::vector<std::int64_t>(plan.strides(0).begin(), plan.strides(0).end())),
              (std::vector<std::int64_t>{0, 0}));
}

TEST(CudaStridedPlanTest, RejectsMismatchedLayoutRanksIncludingEmptyShapes)
{
    const std::array<detail::Layout, 2> layouts{detail::Layout{{3, 1}}, detail::Layout{{1}}};

    EXPECT_THROW((void)detail::cuda::StridedPlan(Shape{2, 3}, layouts), std::invalid_argument);
    EXPECT_THROW((void)detail::cuda::StridedPlan(Shape{0, 3}, layouts), std::invalid_argument);
}
} // namespace minitensor::test
