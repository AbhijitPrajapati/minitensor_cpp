#include <minitensor/types.hpp>

#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

#include "tensor/core/tensor_spec.hpp"
#include "tensor/dispatch/tensor_view.hpp"
#include "tensor/storage/layout.hpp"
#include "tensor/storage/materialization.hpp"
#include "tensor/support/test_buffer.hpp"

namespace minitensor::test
{
static_assert(std::same_as<decltype(std::declval<const detail::TensorView &>().buffer_data<float>()), const float *>);
static_assert(std::same_as<decltype(std::declval<const detail::MutableTensorView &>().buffer_data<float>()), float *>);

TEST(TensorViewTest, ExposesReadOnlyTensorStorage)
{
    const detail::TensorSpec spec{Shape{2, 2}, DType::Float32, Device::cpu(2)};
    const detail::Layout layout{{3, 1}, 1};
    const detail::BufferRef buffer = make_test_buffer(6 * sizeof(float), spec.device);
    const detail::Materialization storage{buffer, layout};
    const detail::TensorView view{spec, storage};

    EXPECT_EQ(view.shape(), spec.shape);
    EXPECT_EQ(view.dtype(), spec.dtype);
    EXPECT_EQ(view.device(), spec.device);
    EXPECT_EQ(view.layout(), layout);
    EXPECT_EQ(&view.buffer(), buffer.get());
    EXPECT_EQ(view.buffer_data<float>(), reinterpret_cast<const float *>(std::as_const(*buffer).data()));
}

TEST(TensorViewTest, ExposesMutableTensorStorage)
{
    const detail::TensorSpec spec{Shape{2, 2}, DType::Float32, Device::cpu(2)};
    const detail::Layout layout{{3, 1}, 1};
    const detail::BufferRef buffer = make_test_buffer(6 * sizeof(float), spec.device);
    const detail::Materialization storage{buffer, layout};
    const detail::MutableTensorView view{spec, storage};

    EXPECT_EQ(view.shape(), spec.shape);
    EXPECT_EQ(view.dtype(), spec.dtype);
    EXPECT_EQ(view.device(), spec.device);
    EXPECT_EQ(view.layout(), layout);
    EXPECT_EQ(&view.buffer(), buffer.get());
    EXPECT_EQ(view.buffer_data<float>(), reinterpret_cast<float *>(buffer->data()));

    view.buffer_data<float>()[layout.offset()] = 3.5F;
    const detail::TensorView read_only{spec, storage};
    EXPECT_FLOAT_EQ(read_only.buffer_data<float>()[layout.offset()], 3.5F);
}

TEST(TensorViewTest, PreservesInt64StorageAndSharedBufferIdentity)
{
    const detail::TensorSpec spec{Shape{2}, DType::Int64, Device::cpu()};
    const detail::BufferRef buffer = make_test_buffer(3 * sizeof(std::int64_t));
    const detail::Materialization storage{buffer, detail::Layout{{-1}, 2}};
    const detail::MutableTensorView output{spec, storage};
    const detail::TensorView input{spec, storage};

    output.buffer_data<std::int64_t>()[2] = 9'007'199'254'740'993;
    EXPECT_EQ(input.buffer_data<std::int64_t>(), output.buffer_data<std::int64_t>());
    EXPECT_EQ(input.buffer_data<std::int64_t>()[input.layout().offset()], 9'007'199'254'740'993);
    EXPECT_EQ(&input.buffer(), &output.buffer());
}

TEST(TensorViewTest, ExposesEmptyStorageWithoutApplyingLayoutOffsets)
{
    const detail::TensorSpec spec{Shape{0}, DType::Float32, Device::cpu()};
    const detail::Materialization storage{make_test_buffer(0), detail::Layout{{1}, 50}};
    const detail::TensorView input{spec, storage};
    const detail::MutableTensorView output{spec, storage};

    EXPECT_EQ(input.buffer_data<float>(), nullptr);
    EXPECT_EQ(output.buffer_data<float>(), nullptr);
}

TEST(TensorViewTest, ValidatesMaterializations)
{
    const detail::TensorSpec spec{Shape{2, 2}, DType::Float32, Device::cpu()};
    const detail::Materialization wrong_rank{make_test_buffer(4 * sizeof(float)), detail::Layout{{1}}};
    EXPECT_THROW((void)detail::TensorView(spec, wrong_rank), std::invalid_argument);

    const detail::Materialization wrong_device{make_test_buffer(4 * sizeof(float), Device::cpu(1)),
                                               detail::Layout::contiguous(spec.shape)};
    EXPECT_THROW((void)detail::MutableTensorView(spec, wrong_device), std::invalid_argument);
}
} // namespace minitensor::test
