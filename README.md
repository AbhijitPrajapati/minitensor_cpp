# MiniTensor

MiniTensor is a lazily evaluated machine learning library written in C++. It features tensor operations with broadcasting and non-contiguous layouts, reverse-mode automatic differentiation, basic module composition, loss functions, optimizers, model persistence, and a CUDA backend.

Rather than running immediately, kernels are executed only when tensor data is requested or tensors are explicitly evaluated. Similarly, automatic differentiation constructs a separate lazy graph instead of evaluating outputs or targets.

Neural network modules act as immutable computation specifications, while their parameters are externally managed by the user. The same goes for optimizer state.

See [`demo.cpp`](demo.cpp) for a complete training demonstration of a composite dense model on a three-class spiral dataset using CUDA when available, with a CPU fallback.

## Building

MiniTensor requires a C++20 compiler and CMake 3.24 or newer. The included CMake presets use Ninja and support GCC, Clang, and MSVC.

```powershell
cmake --preset gcc-release
cmake --build --preset gcc-release
ctest --preset gcc-release
```

CUDA builds require the CUDA Toolkit; use the `gcc-release-cuda` or `gcc-debug-cuda` preset instead.

The training demonstration can be run with:

```powershell
.\build\gcc-release\minitensor_demo.exe
```

On Linux or macOS, use `./build/gcc-release/minitensor_demo`. Replace `gcc-release` in the path with the preset you used.

GoogleTest is downloaded by CMake when the test suite is configured.

## Using as a Library

With this repository at `external/minitensor`, link an existing target to MiniTensor:

```cmake
add_subdirectory(external/minitensor)
target_link_libraries(my_app PRIVATE minitensor::minitensor)
```

Include `<minitensor/minitensor.hpp>` to use the public API. The demo and tests are built only when MiniTensor is the top-level project. CUDA is disabled by default; configure the parent project with `-DENABLE_CUDA=ON` to enable it.

## Current Scope

MiniTensor currently supports CPU and CUDA backends, and provides `Float32` and `Int64` tensors. Operations required for basic training have been implemented, including tensor creation, data transfer, elementwise operations, reductions, matrix multiplication, indexing, and concatenation. Only linear modules are provided at the moment, along with a rudimentary set of loss functions and optimizers. Persistence supports named tensor maps and parameter values, not complete training checkpoints.

## Future Development

Future development may include an expanded selection of datatypes, tensor operations, and modules.
