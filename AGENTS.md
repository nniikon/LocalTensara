# Agent Guide

This project is a CUDA kernel practice harness. Keep changes small, readable, and
compatible with the existing problem layout.

## Layout

```text
CMakeLists.txt
include/tensara/
  cases.hpp          # stable short case hashes and list printing
  cli.hpp            # shared command-line parser
  compare.hpp        # floating-point verification diagnostics
  cuda_check.cuh     # CUDA_CHECK and CUDA_CHECK_LAST
  device_buffer.cuh  # RAII cudaMalloc/cudaFree wrapper
  timing.cuh         # CUDA event benchmark timing and geomean
problems/
  vec_add/
    main.cu          # cases, input generation, CPU reference, harness calls
    kernel.cu        # editable solution implementation
  1d_conv/
    main.cu
    kernel.cu
  matvec/
    main.cu
    kernel.cu
task_desc/
```

Each executable supports:

```bash
--verify
--warmup <N>
--runs <N>
--case <case_hash>
--list-cases
```

## Build and Test

Use Release builds for benchmarking:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCHITECTURES=native
cmake --build build -j
```

If `native` is not supported by the local CMake/CUDA setup, pass a concrete
architecture through `-DCUDA_ARCHITECTURES=<arch>`.

Run a fast smoke check by listing cases:

```bash
./build/bin/vec_add --list-cases
./build/bin/1d_conv --list-cases
./build/bin/matvec --list-cases
```

Run correctness and timing on a single case before broad runs:

```bash
./build/bin/vec_add --verify --case <HASH> --warmup 3 --runs 10
```

## Benchmark Contract

Do not include host work in timed results. Allocation, input generation, CPU
reference computation, H2D copies, and D2H copies must happen outside the CUDA event
timed region. Warmups must run before the start event. The timed region should be
the repeated `solution(...)` call, normalized by `--runs`.

After every kernel launch, call `CUDA_CHECK_LAST()`. CUDA API calls should use
`CUDA_CHECK(...)`. For reliable timing and error reporting, synchronize after
verification launches and synchronize the stop event during benchmark timing.

## Adding a New Problem

1. Add a source directory under `problems/<problem_name>/`.
2. Put the replaceable CUDA solution in `kernel.cu`.
3. Put harness glue in `main.cu`: cases, labels, CPU reference, verification tolerance, and benchmark invocation.
4. Use `tensara::case_hash("<problem>:<case label>")` for stable hashes.
5. Register the executable in `CMakeLists.txt`:

   ```cmake
   add_tensara_problem(<problem_name>
     problems/<problem_name>/main.cu
     problems/<problem_name>/kernel.cu
   )
   ```

6. Keep the solution ABI close to the problem statement, for example:

   ```cpp
   extern "C" void solution(const float* input, float* output, std::size_t n);
   ```

7. Verify failure output must include first mismatch, expected value, actual value,
   maximum absolute error, and maximum relative error.

## Coding Notes

- Prefer shared harness utilities over duplicated parser/timer/checking code.
- Keep problem-specific comparison tolerances in the problem `main.cu`.
- Use deterministic input generation so benchmark and verification runs are reproducible.
- Keep `kernel.cu` easy to replace when practicing new implementations.
- Avoid introducing dependencies unless they materially simplify CUDA development.
