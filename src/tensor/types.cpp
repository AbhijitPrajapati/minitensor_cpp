#include <minitensor/types.hpp>

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef ENABLE_CUDA
#include "tensor/backend/cuda/device_query.hpp"
#endif

namespace minitensor
{
Shape::Shape(std::initializer_list<value_type> dimensions)
    : dimensions_{dimensions}, numel_(validate_and_count(dimensions_))
{
}

Shape::Shape(std::vector<value_type> dimensions)
    : dimensions_{std::move(dimensions)}, numel_(validate_and_count(dimensions_))
{
}

Shape::size_type Shape::rank() const noexcept
{
    return dimensions_.size();
}

bool Shape::is_scalar() const noexcept
{
    return dimensions_.empty();
}

Shape::value_type Shape::operator[](size_type axis) const noexcept
{
    return dimensions_[axis];
}

std::span<const Shape::value_type> Shape::dimensions() const noexcept
{
    return dimensions_;
}

Shape::const_iterator Shape::begin() const noexcept
{
    return dimensions_.cbegin();
}

Shape::const_iterator Shape::end() const noexcept
{
    return dimensions_.cend();
}

Shape::const_iterator Shape::cbegin() const noexcept
{
    return dimensions_.cbegin();
}

Shape::const_iterator Shape::cend() const noexcept
{
    return dimensions_.cend();
}

Shape::size_type Shape::validate_and_count(std::span<const value_type> dimensions)
{
    bool contains_zero = false;
    for (const value_type extent : dimensions)
    {
        if (extent < 0)
        {
            throw std::invalid_argument{"tensor extents cannot be negative"};
        }
        contains_zero |= extent == 0;
    }

    // The entire shape has zero elements regardless of the other
    // extents, multiplication overflow need not be reported.
    if (contains_zero)
    {
        return 0;
    }

    size_type count = 1;

    for (const value_type extent : dimensions)
    {
        const auto converted = static_cast<size_type>(extent);
        if (count > std::numeric_limits<size_type>::max() / converted)
        {
            throw std::overflow_error{"tensor element count overflow"};
        }
        count *= converted;
    }

    return count;
}

std::size_t Shape::numel() const noexcept
{
    return numel_;
}

std::size_t dtype_size(DType dtype)
{
    switch (dtype)
    {
    case DType::Float32:
        return sizeof(float);
    case DType::Int64:
        return sizeof(std::int64_t);
    }
    throw std::invalid_argument{"unrecognized dtype"};
}

std::string_view dtype_name(DType dtype)
{
    switch (dtype)
    {
    case DType::Float32:
        return "float32";
    case DType::Int64:
        return "int64";
    }
    throw std::invalid_argument{"unrecognized dtype"};
}

std::uint32_t device_count(DeviceType type)
{
    switch (type)
    {
    case DeviceType::Cpu:
        // Only a single CPU device is registered on initialization.
        return 1;
    case DeviceType::Cuda:
#ifdef ENABLE_CUDA
        return detail::cuda::cuda_device_count();
#else
        return 0;
#endif
    }
    throw std::invalid_argument{"unrecognized device type"};
}

bool is_device_available(Device device)
{
    return device.index() < device_count(device.type());
}

std::string device_name(Device device)
{
    switch (device.type())
    {
    case DeviceType::Cpu:
        return device.index() == 0 ? "cpu" : "cpu:" + std::to_string(device.index());
    case DeviceType::Cuda:
        return "cuda:" + std::to_string(device.index());
    }
    throw std::invalid_argument{"unrecognized device type"};
}
} // namespace minitensor
