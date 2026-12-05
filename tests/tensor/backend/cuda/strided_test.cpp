#include <minitensor/types.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "tensor/backend/cpu/cpu_runtime.hpp"
#include "tensor/backend/cuda/detail/metadata.hpp"
#include "tensor/backend/cuda/iteration/strided.cuh"
#include "tensor/storage/layout.hpp"
#include "tensor/support/test_runtime.hpp"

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

TEST(CudaStridedPlanTest, DistinguishesScalarSingletonAndEmptyShapesWithoutUploadingMetadata)
{
    TestRuntime runtime;
    for (const Shape &shape : {Shape{}, Shape{1, 1}, Shape{2, 0, 3}})
    {
        const detail::cuda::StridedPlan plan{shape,
                                             std::array<detail::Layout, 1>{detail::Layout::contiguous(shape, 9)}};
        std::vector<std::int64_t> words;
        const auto offset = detail::cuda::append_strided_metadata(words, plan);
        const auto buffer = detail::cuda::upload_metadata(runtime, words);
        const auto view = detail::cuda::strided_view(buffer, plan.rank(), offset);

        EXPECT_EQ(plan.numel(), shape.numel());
        EXPECT_EQ(plan.rank(), 0U);
        EXPECT_EQ(plan.offsets()[0], 9);
        EXPECT_TRUE(plan.extents().empty());
        EXPECT_TRUE(plan.strides(0).empty());
        EXPECT_EQ(view.extents, nullptr);
        EXPECT_EQ(view.strides, nullptr);
        EXPECT_EQ(view.rank, 0U);
    }
    EXPECT_TRUE(runtime.allocation_sizes().empty());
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

TEST(CudaMetadataTest, UploadOutlivesHostGeometryAndMovesWithItsView)
{
    // A byte-addressable CPU runtime verifies upload contents without CUDA hardware.
    detail::cpu::CpuRuntime runtime;
    auto [buffer, view] = [&] {
        const detail::cuda::StridedPlan plan{
            Shape{2, 3}, std::array<detail::Layout, 2>{detail::Layout{{3, 1}}, detail::Layout{{0, 0}}}};
        std::vector<std::int64_t> words;
        const auto offset = detail::cuda::append_strided_metadata(words, plan);
        auto buffer = detail::cuda::upload_metadata(runtime, words);
        const auto view = detail::cuda::strided_view(buffer, plan.rank(), offset);
        return std::pair{std::move(buffer), view};
    }();
    auto moved = std::move(buffer);

    ASSERT_TRUE(moved);
    ASSERT_EQ(view.rank, 1U);
    EXPECT_EQ(view.extents[0], 6);
    EXPECT_EQ(view.strides[0], 1);
    EXPECT_EQ(view.strides[1], 0);
}

TEST(CudaMetadataTest, AppendsIndependentPlansAtWordOffsetsWithoutChangingExistingData)
{
    detail::cpu::CpuRuntime runtime;
    const detail::cuda::StridedPlan outer{Shape{2, 3}, std::array<detail::Layout, 1>{detail::Layout{{3, 1}, 7}}};
    const detail::cuda::StridedPlan reduced{Shape{2, 2}, std::array<detail::Layout, 1>{detail::Layout{{5, -1}, 1}}};
    const detail::cuda::StridedPlan scalar{Shape{}, std::array<detail::Layout, 1>{detail::Layout{}}};
    std::vector<std::int64_t> words{17};
    const auto outer_offset = detail::cuda::append_strided_metadata(words, outer);
    const auto reduced_offset = detail::cuda::append_strided_metadata(words, reduced);
    const auto scalar_offset = detail::cuda::append_strided_metadata(words, scalar);
    const auto buffer = detail::cuda::upload_metadata(runtime, words);
    const auto outer_view = detail::cuda::strided_view(buffer, outer.rank(), outer_offset);
    const auto reduced_view = detail::cuda::strided_view(buffer, reduced.rank(), reduced_offset);
    const auto scalar_view = detail::cuda::strided_view(buffer, scalar.rank(), scalar_offset);

    EXPECT_EQ(outer_offset, 1U);
    EXPECT_EQ(reduced_offset, 3U);
    EXPECT_EQ(scalar_offset, words.size());
    EXPECT_EQ(words.front(), 17);
    ASSERT_EQ(outer_view.rank, 1U);
    EXPECT_EQ(outer_view.extents[0], 6);
    EXPECT_EQ(outer_view.strides[0], 1);
    ASSERT_EQ(reduced_view.rank, 2U);
    EXPECT_EQ(reduced_view.extents[0], 2);
    EXPECT_EQ(reduced_view.extents[1], 2);
    EXPECT_EQ(reduced_view.strides[0], 5);
    EXPECT_EQ(reduced_view.strides[1], -1);
    EXPECT_EQ(scalar_view.rank, 0U);
    EXPECT_EQ(scalar_view.extents, nullptr);
    EXPECT_EQ(scalar_view.strides, nullptr);
}

TEST(CudaMetadataTest, AuxiliaryWordCanFollowGeometryWithoutChangingItsView)
{
    detail::cpu::CpuRuntime runtime;
    const detail::cuda::StridedPlan plan{
        Shape{2, 3},
        std::array<detail::Layout, 3>{detail::Layout{{3, 1}}, detail::Layout{{-3, -1}, 5}, detail::Layout{{0, 0}, 2}}};
    std::vector<std::int64_t> words;
    const auto offset = detail::cuda::append_strided_metadata(words, plan);
    const auto error_offset_bytes = words.size() * sizeof(std::int64_t);
    words.push_back(0);
    const auto buffer = detail::cuda::upload_metadata(runtime, words);
    const auto view = detail::cuda::strided_view(buffer, plan.rank(), offset);
    auto *error = reinterpret_cast<int *>(buffer->data() + error_offset_bytes);
    std::array<int, 1> readback{};

    ASSERT_EQ(view.rank, 1U);
    EXPECT_EQ(view.extents[0], 6);
    EXPECT_EQ(view.strides[0], 1);
    EXPECT_EQ(view.strides[1], -1);
    EXPECT_EQ(view.strides[2], 0);
    runtime.copy_to_host(std::as_writable_bytes(std::span{readback}), *buffer, error_offset_bytes);
    EXPECT_EQ(readback[0], 0);
    *error = 1;
    runtime.copy_to_host(std::as_writable_bytes(std::span{readback}), *buffer, error_offset_bytes);
    EXPECT_EQ(readback[0], 1);
    EXPECT_EQ(view.extents[0], 6);
    EXPECT_EQ(view.strides[2], 0);
}

TEST(CudaMetadataTest, RankZeroGeometryCanShareStorageWithAnAuxiliaryWord)
{
    detail::cpu::CpuRuntime runtime;
    const detail::cuda::StridedPlan plan{Shape{}, std::array<detail::Layout, 1>{detail::Layout{}}};
    std::vector<std::int64_t> words;
    const auto offset = detail::cuda::append_strided_metadata(words, plan);
    words.push_back(0);
    const auto buffer = detail::cuda::upload_metadata(runtime, words);
    const auto view = detail::cuda::strided_view(buffer, plan.rank(), offset);

    ASSERT_TRUE(buffer);
    EXPECT_EQ(view.rank, 0U);
    EXPECT_EQ(view.extents, nullptr);
    EXPECT_EQ(view.strides, nullptr);
    EXPECT_EQ(*reinterpret_cast<const std::int64_t *>(buffer->data()), 0);
}
} // namespace minitensor::test
