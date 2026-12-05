#pragma once

#include <cstdint>
#include <initializer_list>
#include <ranges>
#include <utility>

#include <gtest/gtest.h>

#include <minitensor/data.hpp>
#include <minitensor/host_scalar.hpp>
#include <minitensor/ops/creation.hpp>
#include <minitensor/tensor.hpp>
#include <minitensor/types.hpp>

namespace minitensor::test::conformance
{
// Nonzero ordinals may be used for lazy device-mismatch checks without requiring
// another physical device. Materialized test inputs always use ordinal zero.
[[nodiscard]] inline Device device(std::uint32_t index = 0) noexcept
{
#if defined(MINITENSOR_TEST_CONFORMANCE_CPU) == defined(MINITENSOR_TEST_CONFORMANCE_CUDA)
#error "Select exactly one conformance backend for the test target"
#elif defined(MINITENSOR_TEST_CONFORMANCE_CPU)
    return Device::cpu(index);
#else
    return Device::cuda(index);
#endif
}

[[nodiscard]] inline TensorOptions options(DType dtype = DType::Float32) noexcept
{
    return TensorOptions{dtype, device()};
}

class BackendTest : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        // The public query treats missing CUDA devices/drivers as unavailable;
        // unexpected runtime errors propagate and fail the test.
        if (device().type() == DeviceType::Cuda && !is_device_available(device()))
        {
            GTEST_SKIP() << "No usable CUDA device is available for " << device_name(device());
        }
    }
};

template <TensorElement T>
[[nodiscard]] Tensor make_tensor(std::initializer_list<T> values, Shape shape)
{
    return minitensor::from_data<T>(values, std::move(shape), device());
}

template <typename Range>
    requires(std::ranges::contiguous_range<const Range &> && std::ranges::sized_range<const Range &> &&
             TensorElement<std::ranges::range_value_t<Range>>)
[[nodiscard]] Tensor make_tensor(const Range &values, Shape shape)
{
    return minitensor::from_data(values, std::move(shape), device());
}

[[nodiscard]] inline Tensor make_full(Shape shape, HostScalar value, DType dtype = DType::Float32)
{
    return minitensor::full(std::move(shape), value, options(dtype));
}
} // namespace minitensor::test::conformance
