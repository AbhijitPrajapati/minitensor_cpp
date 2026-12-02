#pragma once

#include <cassert>

#include <minitensor/types.hpp>

#include "tensor/storage/buffer.hpp"

namespace minitensor::detail
{

// Tensor views are the way in which tensor data is represented to backend kernels.
// Mutable tensor views are used for output tensors.

struct TensorSpec;
class Materialization;
class Layout;
class TensorView final
{
  public:
    TensorView(const TensorSpec &spec, const Materialization &materialization);

    [[nodiscard]] const Shape &shape() const noexcept;
    [[nodiscard]] DType dtype() const noexcept;
    [[nodiscard]] Device device() const noexcept;
    [[nodiscard]] const Layout &layout() const noexcept;
    [[nodiscard]] const Buffer &buffer() const noexcept;

    // Typed allocation base in the device address space; apply the layout offset separately.
    template <TensorElement T>
    [[nodiscard]] const T *buffer_data() const noexcept
    {
        assert(dtype() == dtype_of_v<T>);
        return reinterpret_cast<const T *>(buffer().data());
    }

  private:
    const TensorSpec *spec_;
    const Materialization *materialization_;
};

class MutableTensorView final
{
  public:
    MutableTensorView(const TensorSpec &spec, const Materialization &materialization);

    [[nodiscard]] const Shape &shape() const noexcept;
    [[nodiscard]] DType dtype() const noexcept;
    [[nodiscard]] Device device() const noexcept;
    [[nodiscard]] const Layout &layout() const noexcept;
    [[nodiscard]] Buffer &buffer() const noexcept;

    template <TensorElement T>
    [[nodiscard]] T *buffer_data() const noexcept
    {
        assert(dtype() == dtype_of_v<T>);
        return reinterpret_cast<T *>(buffer().data());
    }

  private:
    const TensorSpec *spec_;
    const Materialization *materialization_;
};
} // namespace minitensor::detail
