#include "shape_inference.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <minitensor/types.hpp>

namespace minitensor::detail
{
std::vector<Extent> broadcast_extents(std::span<const Extent> lhs, std::span<const Extent> rhs)
{
    const std::size_t output_rank = std::max(lhs.size(), rhs.size());
    std::vector<Extent> output_extents(output_rank, Extent{1});

    for (std::size_t from_end = 0; from_end < output_rank; ++from_end)
    {
        const Extent lhs_extent = from_end < lhs.size() ? lhs[lhs.size() - 1 - from_end] : Extent{1};
        const Extent rhs_extent = from_end < rhs.size() ? rhs[rhs.size() - 1 - from_end] : Extent{1};

        Extent output_extent;
        if (lhs_extent == rhs_extent)
        {
            output_extent = lhs_extent;
        }
        else if (lhs_extent == 1)
        {
            output_extent = rhs_extent;
        }
        else if (rhs_extent == 1)
        {
            output_extent = lhs_extent;
        }
        else
        {
            throw std::invalid_argument{"tensor shapes cannot be broadcast"};
        }

        output_extents[output_rank - 1 - from_end] = output_extent;
    }

    return output_extents;
}

Shape matmul_output_shape(const Shape &lhs, const Shape &rhs)
{
    if (lhs.rank() == 0 || rhs.rank() == 0)
    {
        throw std::invalid_argument{"matmul requires inputs with rank 1 or greater"};
    }

    const bool lhs_is_vector = lhs.rank() == 1;
    const bool rhs_is_vector = rhs.rank() == 1;

    const Extent lhs_contraction_extent = lhs[lhs.rank() - 1];
    const Extent rhs_contraction_extent = rhs[rhs_is_vector ? 0 : rhs.rank() - 2];
    if (lhs_contraction_extent != rhs_contraction_extent)
    {
        throw std::invalid_argument{"matmul contraction dimensions must match"};
    }

    const Shape::size_type lhs_batch_rank = lhs_is_vector ? 0 : lhs.rank() - 2;
    const Shape::size_type rhs_batch_rank = rhs_is_vector ? 0 : rhs.rank() - 2;

    const auto lhs_batch_extents = lhs.dimensions().first(lhs_batch_rank);
    const auto rhs_batch_extents = rhs.dimensions().first(rhs_batch_rank);
    std::vector<Extent> output_extents = broadcast_extents(lhs_batch_extents, rhs_batch_extents);

    if (!lhs_is_vector)
    {
        output_extents.push_back(lhs[lhs.rank() - 2]);
    }
    if (!rhs_is_vector)
    {
        output_extents.push_back(rhs[rhs.rank() - 1]);
    }

    return Shape{std::move(output_extents)};
}

Shape reduction_shape(const Shape &input_shape, std::span<const Shape::size_type> reduced_axes, bool keep_dim)
{
    std::vector<Extent> output_extents;
    if (keep_dim)
    {
        output_extents.assign(input_shape.begin(), input_shape.end());
        for (const Shape::size_type axis : reduced_axes)
        {
            output_extents[axis] = Extent{1};
        }
    }
    else
    {
        output_extents.reserve(input_shape.rank() - reduced_axes.size());
        auto reduced_axis = reduced_axes.begin();
        for (Shape::size_type axis = 0; axis < input_shape.rank(); ++axis)
        {
            if (reduced_axis != reduced_axes.end() && *reduced_axis == axis)
            {
                ++reduced_axis;
                continue;
            }
            output_extents.push_back(input_shape[axis]);
        }
    }
    return Shape(std::move(output_extents));
}
} // namespace minitensor::detail
