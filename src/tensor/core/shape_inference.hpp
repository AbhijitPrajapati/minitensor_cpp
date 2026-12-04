#pragma once

#include <span>
#include <vector>

#include <minitensor/types.hpp>

namespace minitensor::detail
{
[[nodiscard]] std::vector<Extent> broadcast_extents(std::span<const Extent> lhs, std::span<const Extent> rhs);

[[nodiscard]] Shape matmul_output_shape(const Shape &lhs, const Shape &rhs);

// Reduced axes must be sorted, unique, and in range for the input shape.
[[nodiscard]] Shape reduction_shape(const Shape &input_shape, std::span<const Shape::size_type> reduced_axes,
                                    bool keep_dim);
} // namespace minitensor::detail
