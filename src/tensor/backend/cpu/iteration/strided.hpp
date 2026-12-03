#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <minitensor/types.hpp>

#include "tensor/storage/layout.hpp"

namespace minitensor::detail::cpu
{
// Walks multiple layouts together in logical order using constant-stride runs.
template <std::size_t LayoutCount>
class StridedIterationPlan final
{
    static_assert(LayoutCount > 0, "must provide at least one layout");

  public:
    using offset_type = Layout::offset_type;
    using stride_type = Layout::stride_type;
    using size_type = Shape::size_type;

    StridedIterationPlan(const Shape &shape, const std::array<Layout, LayoutCount> &layouts) : numel_(shape.numel())
    {
        for (std::size_t layout_idx = 0; layout_idx < LayoutCount; ++layout_idx)
        {
            const Layout &layout = layouts[layout_idx];
            if (layout.rank() != shape.rank())
            {
                throw std::invalid_argument{"layout rank does not match shape rank"};
            }
            initial_offsets_[layout_idx] = layout.offset();
        }

        if (numel_ == 0)
        {
            return;
        }

        outer_axes_.reserve(shape.rank());
        for (size_type axis_idx = 0; axis_idx < shape.rank(); ++axis_idx)
        {
            const Extent extent = shape[axis_idx];
            if (extent == 1)
            {
                continue;
            }

            Axis axis{};
            axis.extent = static_cast<size_type>(extent);
            for (std::size_t layout_idx = 0; layout_idx < LayoutCount; ++layout_idx)
            {
                const stride_type step = layouts[layout_idx].stride(axis_idx);
                axis.steps[layout_idx] = step;
                axis.resets[layout_idx] = step * static_cast<offset_type>(extent - 1);
            }
            outer_axes_.push_back(axis);
        }

        // Scalars and shapes containing only singleton dimensions have one logical element.
        if (outer_axes_.empty())
        {
            return;
        }

        run_size_ = outer_axes_.back().extent;
        run_strides_ = outer_axes_.back().steps;
        outer_axes_.pop_back();

        while (!outer_axes_.empty())
        {
            if (run_size_ > static_cast<size_type>(std::numeric_limits<offset_type>::max()))
            {
                break;
            }

            const offset_type run_extent = static_cast<offset_type>(run_size_);
            const Axis &outer_axis = outer_axes_.back();

            // When every layout advances as one physically strided sequence, we can fold the dimension in.
            bool can_fold = true;
            for (std::size_t layout_idx = 0; layout_idx < LayoutCount; ++layout_idx)
            {
                const offset_type outer_step = outer_axis.steps[layout_idx];
                if (outer_step % run_extent != 0 || outer_step / run_extent != run_strides_[layout_idx])
                {
                    can_fold = false;
                    break;
                }
            }

            if (!can_fold)
            {
                break;
            }

            run_size_ *= outer_axis.extent;
            outer_axes_.pop_back();
        }
    }

    // Calls function(linear_index, layout_offsets, layout_strides, run_size).
    // Offsets identify the first logical element in each run. Strides may be
    // positive, negative, or zero; only unit strides imply contiguous access.
    template <typename Function>
        requires std::invocable<Function &, size_type, std::span<const offset_type>, std::span<const stride_type>,
                                size_type>
    void for_each_run(Function &&function) const
    {
        if (numel_ == 0)
        {
            return;
        }

        std::array<offset_type, LayoutCount> offsets = initial_offsets_;
        std::vector<size_type> outer_indices(outer_axes_.size(), size_type{0});

        for (size_type linear = 0; linear < numel_; linear += run_size_)
        {
            // The function is invoked for every run, allowing greater performance
            // compared to a per-element callback.
            std::invoke(function, linear, std::span<const offset_type>{offsets},
                        std::span<const stride_type>{run_strides_}, run_size_);

            if (linear + run_size_ == numel_)
            {
                break;
            }

            for (std::size_t i = outer_axes_.size(); i > 0; --i)
            {
                const std::size_t axis_idx = i - 1;
                const Axis &axis = outer_axes_[axis_idx];
                size_type &index = outer_indices[axis_idx];

                if (index + 1 < axis.extent)
                {
                    ++index;
                    for (std::size_t layout_idx = 0; layout_idx < LayoutCount; ++layout_idx)
                    {
                        offsets[layout_idx] += axis.steps[layout_idx];
                    }
                    break;
                }

                index = 0;
                for (std::size_t layout_idx = 0; layout_idx < LayoutCount; ++layout_idx)
                {
                    offsets[layout_idx] -= axis.resets[layout_idx];
                }
            }
        }
    }

  private:
    struct Axis
    {
        size_type extent;
        std::array<stride_type, LayoutCount> steps;
        std::array<offset_type, LayoutCount> resets;
    };

    size_type numel_;
    size_type run_size_{1};
    std::array<offset_type, LayoutCount> initial_offsets_{};
    std::array<stride_type, LayoutCount> run_strides_{};
    std::vector<Axis> outer_axes_;
};
} // namespace minitensor::detail::cpu
