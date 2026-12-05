#include <minitensor/types.hpp>

#include <gtest/gtest.h>

#include "tensor/backend/cuda/iteration/matmul.hpp"
#include "tensor/storage/layout.hpp"

namespace minitensor::test
{
TEST(CudaMatmulPlanTest, ProducesBroadcastBatchLayoutsAndMatrixGeometry)
{
    const detail::cuda::MatmulPlan plan{Shape{2, 1, 3, 4}, detail::Layout{{-12, 99, 4, 1}, 13},
                                        Shape{5, 4, 6},    detail::Layout{{24, 1, 4}, 2},
                                        Shape{2, 5, 3, 6}, detail::Layout{{90, 18, 6, 1}, 1}};

    EXPECT_EQ(plan.row_count(), 3U);
    EXPECT_EQ(plan.contraction_size(), 4U);
    EXPECT_EQ(plan.column_count(), 6U);
    EXPECT_EQ(plan.lhs_strides(), (detail::cuda::MatmulPlan::MatrixStrides{4, 1}));
    EXPECT_EQ(plan.rhs_strides(), (detail::cuda::MatmulPlan::MatrixStrides{1, 4}));
    EXPECT_EQ(plan.batch_shape(), (Shape{2, 5}));
    EXPECT_EQ(plan.lhs_batch_layout(), (detail::Layout{{-12, 0}, 13}));
    EXPECT_EQ(plan.rhs_batch_layout(), (detail::Layout{{0, 24}, 2}));
    EXPECT_EQ(plan.output_offset(), 1);
}
} // namespace minitensor::test
