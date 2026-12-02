#pragma once

#include <cassert>
#include <minitensor/types.hpp>

#include "tensor/dispatch/tensor_view.hpp"

namespace minitensor::detail
{

// These helper functions access buffers and return pointers.

template <TensorElement T, typename BufferType>
[[nodiscard]] const T *data(const TensorView &view)
{
    assert(view.dtype() == dtype_of_v<T>);
    const auto &buffer = dynamic_cast<const BufferType &>(view.buffer());
    return reinterpret_cast<const T *>(buffer.data());
}

template <TensorElement T, typename BufferType>
[[nodiscard]] T *data(const MutableTensorView &view)
{
    assert(view.dtype() == dtype_of_v<T>);
    auto &buffer = dynamic_cast<BufferType &>(view.buffer());
    return reinterpret_cast<T *>(buffer.data());
}
} // namespace minitensor::detail