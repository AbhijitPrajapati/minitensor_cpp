#pragma once

#include <cstddef>
#include <memory>

#include <minitensor/types.hpp>

#include "tensor/storage/buffer.hpp"

namespace minitensor::test
{
class TestBuffer final : public detail::Buffer
{
  public:
    TestBuffer(Device device, std::size_t size_bytes)
        : device_{device}, size_bytes_{size_bytes},
          data_{size_bytes == 0 ? nullptr : std::make_unique<std::byte[]>(size_bytes)}
    {
    }

    [[nodiscard]] Device device() const noexcept override
    {
        return device_;
    }

    [[nodiscard]] std::size_t size_bytes() const noexcept override
    {
        return size_bytes_;
    }

    [[nodiscard]] std::byte *data() noexcept override
    {
        return data_.get();
    }

    [[nodiscard]] const std::byte *data() const noexcept override
    {
        return data_.get();
    }

  private:
    Device device_;
    std::size_t size_bytes_;
    std::unique_ptr<std::byte[]> data_;
};

inline detail::BufferRef make_test_buffer(std::size_t size_bytes, Device device = Device::cpu())
{
    return std::make_shared<TestBuffer>(device, size_bytes);
}
} // namespace minitensor::test
