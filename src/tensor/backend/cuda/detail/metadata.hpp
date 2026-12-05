#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "tensor/backend/cuda/iteration/strided.cuh"
#include "tensor/backend/device_runtime.hpp"

namespace minitensor::detail::cuda
{
// Append extents and operand-major strides. Return the starting offset in words.
template <std::size_t N>
[[nodiscard]] std::size_t append_strided_metadata(std::vector<std::int64_t> &words, const StridedPlan<N> &plan)
{
    if (plan.rank() > (words.max_size() - words.size()) / (N + 1))
    {
        throw std::length_error{"CUDA metadata size exceeds vector capacity"};
    }
    const auto offset = words.size();
    words.reserve(offset + plan.rank() * (N + 1));
    const auto extents = plan.extents();
    words.insert(words.end(), extents.begin(), extents.end());
    for (std::size_t operand = 0; operand < N; ++operand)
    {
        const auto strides = plan.strides(operand);
        words.insert(words.end(), strides.begin(), strides.end());
    }
    return offset;
}

// The caller retains the returned buffer until all uses of its views complete.
[[nodiscard]] inline BufferRef upload_metadata(DeviceRuntime &runtime, std::span<const std::int64_t> words)
{
    if (words.empty())
    {
        return {};
    }
    const auto bytes = std::as_bytes(words);
    BufferRef buffer = runtime.allocate(bytes.size());
    runtime.copy_from_host(*buffer, 0, bytes);
    return buffer;
}

// Rank-zero geometry needs no storage. Other views refer to a packed plan at word_offset.
[[nodiscard]] inline StridedView strided_view(const BufferRef &buffer, std::size_t rank,
                                              std::size_t word_offset) noexcept
{
    if (rank == 0)
    {
        return {};
    }
    assert(buffer);
    const auto *base = reinterpret_cast<const std::int64_t *>(buffer->data()) + word_offset;
    return {base, base + rank, rank};
}
} // namespace minitensor::detail::cuda
