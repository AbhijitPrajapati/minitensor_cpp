#include <minitensor/types.hpp>

#include <array>
#include <span>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "tensor/backend/cpu/iteration/strided.hpp"
#include "tensor/storage/layout.hpp"

namespace minitensor::test
{
TEST(CpuStridedIterationPlanTest, ProducesRunsForStridedAndBroadcastLayouts)
{
    const Shape shape{2, 3};
    const std::array<detail::Layout, 2> layouts{detail::Layout{{-3, 1}, 3}, detail::Layout{{0, 1}}};
    const detail::cpu::StridedIterationPlan<2> plan{shape, layouts};
    std::vector<Shape::size_type> linear_indices;
    std::vector<std::vector<detail::Layout::offset_type>> offsets;
    std::vector<std::vector<detail::Layout::stride_type>> strides;
    std::vector<Shape::size_type> run_sizes;

    plan.for_each_run([&](Shape::size_type linear, std::span<const detail::Layout::offset_type> run_offsets,
                          std::span<const detail::Layout::stride_type> run_strides, Shape::size_type run_size) {
        linear_indices.push_back(linear);
        offsets.emplace_back(run_offsets.begin(), run_offsets.end());
        strides.emplace_back(run_strides.begin(), run_strides.end());
        run_sizes.push_back(run_size);
    });

    EXPECT_EQ(linear_indices, (std::vector<Shape::size_type>{0, 3}));
    EXPECT_EQ(offsets, (std::vector<std::vector<detail::Layout::offset_type>>{{3, 0}, {0, 0}}));
    EXPECT_EQ(strides, (std::vector<std::vector<detail::Layout::stride_type>>{{1, 1}, {1, 1}}));
    EXPECT_EQ(run_sizes, (std::vector<Shape::size_type>{3, 3}));
}

TEST(CpuStridedIterationPlanTest, CoalescesOnlyTheSuffixSharedByEveryLayout)
{
    const std::array<detail::Layout, 3> layouts{detail::Layout{{12, 4, 1}, 1}, detail::Layout{{0, 4, 1}},
                                                detail::Layout{{-12, -4, -1}, 23}};
    const detail::cpu::StridedIterationPlan<3> plan{Shape{2, 3, 4}, layouts};

    // Traversal state belongs to the call, so a plan can be visited again.
    for (int pass = 0; pass < 2; ++pass)
    {
        std::vector<std::array<detail::Layout::offset_type, 3>> offsets;
        plan.for_each_run([&](Shape::size_type linear, std::span<const detail::Layout::offset_type> run_offsets,
                              std::span<const detail::Layout::stride_type> strides, Shape::size_type size) {
            EXPECT_EQ(linear, offsets.size() * 12);
            EXPECT_EQ(size, 12);
            ASSERT_EQ(run_offsets.size(), 3);
            ASSERT_EQ(strides.size(), 3);
            EXPECT_EQ(strides[0], 1);
            EXPECT_EQ(strides[1], 1);
            EXPECT_EQ(strides[2], -1);
            offsets.push_back({run_offsets[0], run_offsets[1], run_offsets[2]});
        });

        EXPECT_EQ(offsets, (std::vector<std::array<detail::Layout::offset_type, 3>>{{1, 0, 23}, {13, 0, 11}}));
    }
}

TEST(CpuStridedIterationPlanTest, CoalescesReversedAndBroadcastLayoutsIgnoringSingletonStrides)
{
    const std::array<detail::Layout, 2> layouts{detail::Layout{{-3, 99, -1}, 5}, detail::Layout{{0, 7, 0}, 2}};
    const detail::cpu::StridedIterationPlan<2> plan{Shape{2, 1, 3}, layouts};
    std::size_t calls = 0;

    plan.for_each_run([&](Shape::size_type linear, std::span<const detail::Layout::offset_type> offsets,
                          std::span<const detail::Layout::stride_type> strides, Shape::size_type size) {
        ++calls;
        EXPECT_EQ(linear, 0);
        EXPECT_EQ(offsets[0], 5);
        EXPECT_EQ(offsets[1], 2);
        EXPECT_EQ(strides[0], -1);
        EXPECT_EQ(strides[1], 0);
        EXPECT_EQ(size, 6);
    });

    EXPECT_EQ(calls, 1);
}

TEST(CpuStridedIterationPlanTest, HandlesScalarSingletonAndEmptyShapes)
{
    for (const Shape &shape : {Shape{}, Shape{1, 1}, Shape{0, 3}})
    {
        const std::array<detail::Layout, 1> layouts{detail::Layout::contiguous(shape, 7)};
        const detail::cpu::StridedIterationPlan<1> plan{shape, layouts};
        std::size_t calls = 0;

        plan.for_each_run([&](Shape::size_type linear, std::span<const detail::Layout::offset_type> offsets,
                              std::span<const detail::Layout::stride_type> strides, Shape::size_type size) {
            ++calls;
            EXPECT_EQ(linear, 0);
            EXPECT_EQ(offsets[0], 7);
            EXPECT_EQ(strides[0], 0);
            EXPECT_EQ(size, 1);
        });

        EXPECT_EQ(calls, shape.numel());
    }
}

TEST(CpuStridedIterationPlanTest, RejectsMismatchedLayoutRanksIncludingEmptyShapes)
{
    const std::array<detail::Layout, 2> layouts{detail::Layout{{3, 1}}, detail::Layout{{1}}};

    EXPECT_THROW((void)detail::cpu::StridedIterationPlan<2>(Shape{2, 3}, layouts), std::invalid_argument);
    EXPECT_THROW((void)detail::cpu::StridedIterationPlan<2>(Shape{0, 3}, layouts), std::invalid_argument);
}
} // namespace minitensor::test
