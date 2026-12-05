#include <minitensor/types.hpp>

#include <array>
#include <cstdint>
#include <span>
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
TEST(CudaMetadataTest, RankZeroPlansDoNotAllocateOrExposeMetadata)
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

        EXPECT_TRUE(words.empty());
        EXPECT_EQ(buffer, nullptr);
        EXPECT_EQ(view.extents, nullptr);
        EXPECT_EQ(view.strides, nullptr);
        EXPECT_EQ(view.rank, 0U);
    }
    EXPECT_TRUE(runtime.allocation_sizes().empty());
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
