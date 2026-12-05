#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include <minitensor/types.hpp>

#include "tensor/storage/layout.hpp"

namespace minitensor::detail::cuda
{
// Non-owning device view of a plan's extents and operand-major strides.
struct StridedView
{
    const std::int64_t *extents{nullptr};
    const std::int64_t *strides{nullptr};
    std::size_t rank{0};
};

// Host-side geometry for layouts already aligned to one logical iteration shape.
// Simplification preserves logical order, including negative and broadcast strides.
template <std::size_t N>
class StridedPlan final
{
    static_assert(N > 0, "must provide at least one layout");

  public:
    StridedPlan(const Shape &shape, const std::array<Layout, N> &layouts) : numel_(shape.numel())
    {
        for (std::size_t operand = 0; operand < N; ++operand)
        {
            if (layouts[operand].rank() != shape.rank())
            {
                throw std::invalid_argument{"layout rank does not match iteration shape rank"};
            }
            offsets_[operand] = layouts[operand].offset();
        }
        if (numel_ == 0)
        {
            return;
        }

        std::vector<Axis> axes;
        axes.reserve(shape.rank());
        for (std::size_t axis = 0; axis < shape.rank(); ++axis)
        {
            if (shape[axis] == 1)
            {
                continue;
            }
            Axis current{shape[axis], {}};
            for (std::size_t operand = 0; operand < N; ++operand)
            {
                current.strides[operand] = layouts[operand].stride(axis);
            }
            if (!axes.empty() && can_merge(axes.back(), current))
            {
                axes.back().extent *= current.extent;
                axes.back().strides = current.strides;
            }
            else
            {
                axes.push_back(current);
            }
        }

        rank_ = axes.size();
        geometry_.reserve(rank_ * (N + 1));
        for (const Axis &axis : axes)
        {
            geometry_.push_back(axis.extent);
        }
        for (std::size_t operand = 0; operand < N; ++operand)
        {
            for (const Axis &axis : axes)
            {
                geometry_.push_back(axis.strides[operand]);
            }
        }
    }

    [[nodiscard]] std::size_t numel() const noexcept
    {
        return numel_;
    }
    [[nodiscard]] std::size_t rank() const noexcept
    {
        return rank_;
    }
    [[nodiscard]] const std::array<std::int64_t, N> &offsets() const noexcept
    {
        return offsets_;
    }
    [[nodiscard]] std::span<const std::int64_t> extents() const noexcept
    {
        return std::span<const std::int64_t>{geometry_}.first(rank_);
    }
    [[nodiscard]] std::span<const std::int64_t> strides(std::size_t operand) const noexcept
    {
        assert(operand < N);
        return std::span<const std::int64_t>{geometry_}.subspan(rank_ * (operand + 1), rank_);
    }

  private:
    struct Axis
    {
        Extent extent;
        std::array<std::int64_t, N> strides;
    };

    static bool can_merge(const Axis &outer, const Axis &inner) noexcept
    {
        if (outer.extent > std::numeric_limits<Extent>::max() / inner.extent)
        {
            return false;
        }
        for (std::size_t operand = 0; operand < N; ++operand)
        {
            const auto step = outer.strides[operand];
            // Division avoids overflowing inner.extent * inner.strides[operand].
            if (step % inner.extent != 0 || step / inner.extent != inner.strides[operand])
            {
                return false;
            }
        }
        return true;
    }

    std::size_t numel_;
    std::size_t rank_{0};
    std::array<std::int64_t, N> offsets_{};
    std::vector<std::int64_t> geometry_;
};

#if defined(__CUDACC__)
// Decode a row-major logical index once for all operands. Strides are packed operand-major: strides[operand * rank +
// axis]. Offsets initially contain each operand's storage offset and receive its final element offset. Call only for
// valid logical indices of a nonempty iteration shape; extents are therefore positive. Rank zero leaves the initial
// scalar offsets unchanged.
template <std::size_t OperandCount>
__device__ inline void strided_offsets(std::size_t linear, const std::int64_t *extents, const std::int64_t *strides,
                                       std::size_t rank, std::int64_t (&offsets)[OperandCount])
{
    static_assert(OperandCount > 0);
    for (std::size_t axis = rank; axis > 0;)
    {
        --axis;
        const auto extent = static_cast<std::size_t>(extents[axis]);
        const auto coordinate = static_cast<std::int64_t>(linear % extent);
        linear /= extent;
        for (std::size_t operand = 0; operand < OperandCount; ++operand)
        {
            offsets[operand] += coordinate * strides[operand * rank + axis];
        }
    }
}
#endif
} // namespace minitensor::detail::cuda
