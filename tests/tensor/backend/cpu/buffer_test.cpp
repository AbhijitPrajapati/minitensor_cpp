#include <minitensor/types.hpp>

#include <cstdint>
#include <stdexcept>

#include <gtest/gtest.h>

#include "tensor/backend/cpu/cpu_buffer.hpp"

namespace minitensor::test
{
TEST(CpuBufferTest, RejectsNonCpuDevices)
{
    EXPECT_THROW((detail::cpu::CpuBuffer{0, Device::cuda()}), std::invalid_argument);
}

TEST(CpuBufferTest, ExposesAlignedStorageThroughTheBufferInterface)
{
    detail::cpu::CpuBuffer buffer{2 * sizeof(float), Device::cpu(2)};
    detail::Buffer &base_buffer = buffer;
    const detail::Buffer &const_buffer = buffer;

    EXPECT_EQ(buffer.device(), Device::cpu(2));
    EXPECT_EQ(buffer.size_bytes(), 2 * sizeof(float));
    ASSERT_NE(buffer.data(), nullptr);
    EXPECT_EQ(base_buffer.data(), buffer.data());
    EXPECT_EQ(const_buffer.data(), buffer.data());
    const auto address = reinterpret_cast<std::uintptr_t>(buffer.data());
    EXPECT_EQ(address % detail::cpu::CpuBuffer::alignment, 0U);
}

TEST(CpuBufferTest, RepresentsAnEmptyBufferWithoutAllocation)
{
    detail::cpu::CpuBuffer buffer{0};
    detail::Buffer &base_buffer = buffer;
    const detail::Buffer &const_buffer = buffer;

    EXPECT_EQ(buffer.device(), Device::cpu());
    EXPECT_EQ(buffer.size_bytes(), 0U);
    EXPECT_EQ(buffer.data(), nullptr);
    EXPECT_EQ(base_buffer.data(), nullptr);
    EXPECT_EQ(const_buffer.data(), nullptr);
}
} // namespace minitensor::test
