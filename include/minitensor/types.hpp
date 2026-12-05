#pragma once

#include <concepts>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace minitensor
{
using Extent = std::int64_t;

// This is a user-facing, unnormalized axis type. Shape::size_type is used
// internally for normalized axes.
using Axis = std::int64_t;

class Shape final
{
  public:
    using value_type = Extent;
    using size_type = std::size_t;
    using const_iterator = std::vector<value_type>::const_iterator;

    // The default constructor constructs a scalar shape.
    Shape() = default;

    Shape(std::initializer_list<value_type> dimensions);
    explicit Shape(std::vector<value_type> dimensions);

    [[nodiscard]] size_type rank() const noexcept;
    [[nodiscard]] bool is_scalar() const noexcept;

    [[nodiscard]] value_type operator[](size_type axis) const noexcept;

    [[nodiscard]] std::span<const value_type> dimensions() const noexcept;

    [[nodiscard]] const_iterator begin() const noexcept;
    [[nodiscard]] const_iterator end() const noexcept;
    [[nodiscard]] const_iterator cbegin() const noexcept;
    [[nodiscard]] const_iterator cend() const noexcept;

    [[nodiscard]] size_type numel() const noexcept;

    friend bool operator==(const Shape &, const Shape &) = default;

  private:
    [[nodiscard]] static size_type validate_and_count(std::span<const value_type> dimensions);

    std::vector<value_type> dimensions_;
    size_type numel_{1};
};

enum class DType : std::uint8_t
{
    Float32,
    Int64
};

[[nodiscard]] std::size_t dtype_size(DType dtype);
[[nodiscard]] std::string_view dtype_name(DType dtype);

// Discern between categories of DTypes
[[nodiscard]] constexpr bool is_floating_point(DType dtype) noexcept
{
    return dtype == DType::Float32;
}

[[nodiscard]] constexpr bool is_integral(DType dtype) noexcept
{
    return dtype == DType::Int64;
}

namespace detail
{
// DTypeOf maps C++ types to DTypes.
template <typename T>
struct DTypeOf;

template <>
struct DTypeOf<float> final
{
    static constexpr DType value = DType::Float32;
};

template <>
struct DTypeOf<std::int64_t> final
{
    static constexpr DType value = DType::Int64;
};
} // namespace detail

// Backend-agnostic concept used for data transfer
template <typename T>
concept TensorElement = std::same_as<T, std::remove_cv_t<T>> && requires {
    { detail::DTypeOf<T>::value } -> std::convertible_to<DType>;
};

template <TensorElement T>
inline constexpr DType dtype_of_v = detail::DTypeOf<T>::value;

enum class DeviceType : std::uint8_t
{
    Cpu,
    Cuda,
};

class Device final
{
  public:
    constexpr Device() noexcept = default;
    [[nodiscard]] static constexpr Device cpu(std::uint32_t index = 0) noexcept
    {
        return Device{DeviceType::Cpu, index};
    }

    [[nodiscard]] static constexpr Device cuda(std::uint32_t index = 0) noexcept
    {
        return Device{DeviceType::Cuda, index};
    }

    [[nodiscard]] constexpr DeviceType type() const noexcept
    {
        return type_;
    }

    [[nodiscard]] constexpr std::uint32_t index() const noexcept
    {
        return index_;
    }

    friend constexpr bool operator==(const Device &, const Device &) = default;

  private:
    constexpr Device(DeviceType type, std::uint32_t index) noexcept : type_{type}, index_{index}
    {
    }

    DeviceType type_{DeviceType::Cpu};
    std::uint32_t index_{0};
};

// Device queries/availability
[[nodiscard]] std::uint32_t device_count(DeviceType type);
[[nodiscard]] bool is_device_available(Device device);
[[nodiscard]] std::string device_name(Device device);

// User-facing structure for Tensor specifications
struct TensorOptions final
{
    DType dtype{DType::Float32};
    Device device{Device::cpu()};

    friend bool operator==(const TensorOptions &, const TensorOptions &) = default;
};

} // namespace minitensor
