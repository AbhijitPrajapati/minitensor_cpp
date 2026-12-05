# Test organization

Tests are grouped by the responsibility they verify. CPU and CUDA share public
behavior tests; their implementation tests may differ where their mechanisms do.

```text
tests/
  support/                    # Helpers shared across modules/backends
  tensor/
    public/                   # Defaults, value types, API plumbing, queries, transfers
      conformance/            # Shared operation, evaluation, and gradient contracts
        autograd/
    internal/                 # Shared implementation components
      core/
      storage/
      graph/
      dispatch/
      execution/
      autograd/
    backend/
      cpu/                    # Runtime, registration, iteration/, kernels/, support/
      cuda/                   # Buffer, runtime, registration, iteration/, detail/,
                              # kernels/, support/
    support/                  # Tensor assertions and shared tensor test doubles
  nn/
    public/                   # Parameters, modules, losses, optimizers, integration
    support/
  persistence/
    public/                   # Tensor and parameter persistence contracts
    internal/                 # Binary archive encoding, validation, and stream handling
```

## Public conformance

The same source list is compiled into `tensor.conformance.cpu` and, in CUDA builds,
`tensor.conformance.cuda`. Tests use the public API and independent expected
results, with numerical tolerances where appropriate. They do not use CPU results
as the CUDA oracle or require bitwise equality between backends.

Every conformance fixture derives from `BackendTest` in `backend.hpp`, including
parameterized fixtures. Use `make_tensor`, `make_full`, and `options()` to construct
inputs on the selected backend. Explicit `device(1)` ordinals in lazy validation
tests do not require a second physical device. CUDA conformance cases skip when
the public availability query reports no usable device; unexpected query or
execution errors fail the tests.

Public tests outside conformance run once per build. These include default CPU
behavior, device queries, key derivation, and explicit transfers between devices.
Operation validation can stay alongside the corresponding conformance cases.

Backend tests focus on implementation contracts: planning, metadata, storage
offsets, sentinels, registration, and launch boundaries. Testing the same operation
at public and backend levels is useful when the assertions protect different
contracts. Files and case counts need not match between backends.

Within each backend, `iteration/` tests host-side planning and `kernels/` tests
direct kernel invocation through the backend's own harness. CUDA metadata packing,
upload lifetime, and view construction are tested separately in `cuda/detail/`;
these tests use host storage and run without a GPU. Registration tests cover the
complete kernel-backed primitive set and exclude the other device type.

The shared `support/cuda_device_test.hpp` fixture handles availability and restores
the caller's current CUDA device for backend and public transfer tests. It skips
only missing-driver/device cases; unexpected CUDA errors fail. Conformance keeps
its public-API-only fixture, which does not depend on the CUDA runtime headers.

NN and persistence keep their existing public/internal responsibilities. An
internal fixture used to construct an unusual public input does not change which
contract a test verifies.

Run shared behavior tests with `ctest --preset gcc-debug -L conformance`, or
`ctest --preset gcc-debug-cuda -L conformance` for both backend targets. A passing
CUDA test executable with skipped cases does not establish GPU execution coverage.
