#include <minitensor/random.hpp>
#include <minitensor/types.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <gtest/gtest.h>

#include "support/cuda_device_test.hpp"
#include "tensor/backend/cuda/support/kernel_harness.hpp"
#include "tensor/core/tensor_spec.hpp"
#include "tensor/dispatch/tensor_view.hpp"
#include "tensor/primitives/creation/full.hpp"
#include "tensor/primitives/creation/normal.hpp"
#include "tensor/primitives/creation/uniform.hpp"
#include "tensor/storage/layout.hpp"
#include "tensor/storage/materialization.hpp"

namespace minitensor::test
{
using CudaCreationKernelTest = CudaDeviceTest;

TEST_F(CudaCreationKernelTest, FullWritesOffsetAndEmptyOutputs)
{
    CudaKernelHarness harness;
    const detail::TensorSpec spec{Shape{2, 3}, DType::Float32, Device::cuda()};
    const detail::BufferRef buffer = harness.allocate<float>(8);
    const std::array<float, 8> initial{-10, -10, -10, -10, -10, -10, -10, -10};
    harness.copy_from_host<float>(buffer, initial);
    const detail::Materialization storage{buffer, detail::Layout{{3, 1}, 1}};
    const detail::MutableTensorView output{spec, storage};
    const detail::FullPrimitive primitive{spec, 2.5F};
    harness.invoke(primitive, std::span<const detail::TensorView>{}, output);

    EXPECT_EQ(harness.copy_to_host<float>(buffer), (std::vector<float>{-10, 2.5F, 2.5F, 2.5F, 2.5F, 2.5F, 2.5F, -10}));

    const detail::TensorSpec empty_spec{Shape{2, 0}, DType::Float32, Device::cuda()};
    const detail::BufferRef empty_buffer = harness.allocate<float>(0);
    const detail::Materialization empty_storage{empty_buffer, detail::Layout::contiguous(empty_spec.shape)};
    const detail::MutableTensorView empty_output{empty_spec, empty_storage};
    const detail::FullPrimitive empty_primitive{empty_spec, 4.0F};
    EXPECT_NO_THROW(harness.invoke(empty_primitive, std::span<const detail::TensorView>{}, empty_output));
}

TEST_F(CudaCreationKernelTest, FullPreservesInt64ValuesAndOutputOffsets)
{
    CudaKernelHarness harness;
    const detail::TensorSpec spec{Shape{3}, DType::Int64, Device::cuda()};
    const detail::BufferRef buffer = harness.allocate<std::int64_t>(5);
    const std::array<std::int64_t, 5> initial{-10, -10, -10, -10, -10};
    harness.copy_from_host<std::int64_t>(buffer, initial);
    const detail::Materialization storage{buffer, detail::Layout{{1}, 1}};
    const detail::MutableTensorView output{spec, storage};
    constexpr std::int64_t value = 9'007'199'254'740'993;
    const detail::FullPrimitive primitive{spec, value};
    harness.invoke(primitive, std::span<const detail::TensorView>{}, output);

    EXPECT_EQ(harness.copy_to_host<std::int64_t>(buffer), (std::vector<std::int64_t>{-10, value, value, value, -10}));
}

TEST_F(CudaCreationKernelTest, FullHandlesScalarAndMultiBlockTailsWithOutputOffsets)
{
    CudaKernelHarness harness;
    for (const Shape &shape : {Shape{}, Shape{1003}})
    {
        SCOPED_TRACE(shape.numel());
        const auto count = shape.numel();
        const detail::TensorSpec spec{shape, DType::Float32, Device::cuda()};
        const auto buffer = harness.allocate<float>(count + 2);
        const std::vector<float> initial(count + 2, -10.0F);
        harness.copy_from_host<float>(buffer, initial);
        const detail::Materialization storage{buffer, detail::Layout::contiguous(shape, 1)};
        const detail::FullPrimitive primitive{spec, 2.5F};
        harness.invoke(primitive, std::span<const detail::TensorView>{}, {spec, storage});

        std::vector<float> expected(count + 2, 2.5F);
        expected.front() = -10.0F;
        expected.back() = -10.0F;
        EXPECT_EQ(harness.copy_to_host<float>(buffer), expected);
    }
}

TEST_F(CudaCreationKernelTest, RandomKernelsHonorOutputOffsets)
{
    CudaKernelHarness harness;
    const detail::TensorSpec spec{Shape{4099}, DType::Float32, Device::cuda()};
    const detail::BufferRef buffer = harness.allocate<float>(4101);
    const std::vector<float> initial(4101, -100.0F);
    const detail::Materialization storage{buffer, detail::Layout::contiguous(spec.shape, 1)};
    const detail::MutableTensorView output{spec, storage};
    const auto expect_offset = [&](const detail::Primitive &primitive) {
        SCOPED_TRACE(primitive.id().value());
        harness.copy_from_host<float>(buffer, initial);
        harness.invoke(primitive, std::span<const detail::TensorView>{}, output);
        const auto values = harness.copy_to_host<float>(buffer);
        EXPECT_FLOAT_EQ(values.front(), -100.0F);
        EXPECT_FLOAT_EQ(values.back(), -100.0F);
        EXPECT_TRUE(std::all_of(values.begin() + 1, values.end() - 1,
                                [](float value) { return std::isfinite(value) && value != -100.0F; }));
    };
    expect_offset(detail::UniformPrimitive{spec, -2.0F, 3.0F, RandomKey{101}});
    expect_offset(detail::NormalPrimitive{spec, 1.5F, 2.0F, RandomKey{401}});
}

TEST_F(CudaCreationKernelTest, UniformSupportsScalarsEmptyOutputsAndEqualBounds)
{
    CudaKernelHarness harness;
    for (const Shape &shape : {Shape{}, Shape{2, 0}, Shape{1003}})
    {
        SCOPED_TRACE(shape.numel());
        const auto count = shape.numel();
        const detail::TensorSpec spec{shape, DType::Float32, Device::cuda()};
        const detail::BufferRef buffer = harness.allocate<float>(count + 2);
        const std::vector<float> initial(count + 2, -100.0F);
        harness.copy_from_host<float>(buffer, initial);
        const detail::Materialization storage{buffer, detail::Layout::contiguous(shape, 1)};
        const detail::MutableTensorView output{spec, storage};

        const detail::UniformPrimitive primitive{spec, 0.0F, 1.0F, RandomKey{301}};
        harness.invoke(primitive, std::span<const detail::TensorView>{}, output);
        const auto values = harness.copy_to_host<float>(buffer);
        EXPECT_FLOAT_EQ(values.front(), -100.0F);
        EXPECT_FLOAT_EQ(values.back(), -100.0F);
        EXPECT_TRUE(std::all_of(values.begin() + 1, values.end() - 1,
                                [](float value) { return value >= 0.0F && value < 1.0F; }));

        const detail::UniformPrimitive constant{spec, 3.5F, 3.5F, RandomKey{302}};
        harness.invoke(constant, std::span<const detail::TensorView>{}, output);
        std::vector<float> expected(count + 2, 3.5F);
        expected.front() = -100.0F;
        expected.back() = -100.0F;
        EXPECT_EQ(harness.copy_to_host<float>(buffer), expected);
    }
}

TEST_F(CudaCreationKernelTest, NormalSupportsScalarsEmptyOutputsAndZeroStandardDeviation)
{
    CudaKernelHarness harness;
    for (const Shape &shape : {Shape{}, Shape{2, 0}, Shape{1003}})
    {
        SCOPED_TRACE(shape.numel());
        const auto count = shape.numel();
        const detail::TensorSpec spec{shape, DType::Float32, Device::cuda()};
        const detail::BufferRef buffer = harness.allocate<float>(count + 2);
        const std::vector<float> initial(count + 2, -100.0F);
        harness.copy_from_host<float>(buffer, initial);
        const detail::Materialization storage{buffer, detail::Layout::contiguous(shape, 1)};
        const detail::MutableTensorView output{spec, storage};

        const detail::NormalPrimitive primitive{spec, 0.0F, 1.0F, RandomKey{501}};
        harness.invoke(primitive, std::span<const detail::TensorView>{}, output);
        const auto values = harness.copy_to_host<float>(buffer);
        EXPECT_FLOAT_EQ(values.front(), -100.0F);
        EXPECT_FLOAT_EQ(values.back(), -100.0F);
        EXPECT_TRUE(std::all_of(values.begin() + 1, values.end() - 1,
                                [](float value) { return std::isfinite(value) && value != -100.0F; }));

        const detail::NormalPrimitive constant{spec, -3.5F, 0.0F, RandomKey{502}};
        harness.invoke(constant, std::span<const detail::TensorView>{}, output);
        std::vector<float> expected(count + 2, -3.5F);
        expected.front() = -100.0F;
        expected.back() = -100.0F;
        EXPECT_EQ(harness.copy_to_host<float>(buffer), expected);
    }
}
} // namespace minitensor::test
