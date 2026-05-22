## Goal

Build a convenient local development environment for developing, testing, benchmarking, and profiling CUDA kernels.

The environment is intended for LeetCode/Tensara-style GPU kernel practice: each problem has a description, a CPU reference implementation, generated test cases, correctness checks, and reproducible CUDA-event benchmarks.

## Hardware / assumptions

- Target local machine has an NVIDIA GPU and CUDA Toolkit installed.
- The project should support modern NVIDIA GPUs, including RTX 50-series if the installed CUDA version supports it.
- Prefer CMake unless there is a strong reason not to.

## Problems

Problems are located in:

```text
task_desc/*.md
```

For now, there are 3 cases: 1d convolution, matvec and vecadd

Each problem should produce one executable.

Example:

```bash
./vec_add --verify --warmup 10 --runs 50
```

Each problem should have a corresponding source directory, for example:

```text
problems/
  vec_add/
    *.cu
    *.cpp
    kernel.cu // the solution
```

The agent should create this structure if missing.

## Project output

The project must build one executable per problem.

Example executables:

```bash
./build/bin/vec_add
./build/bin/reduce_sum
./build/bin/matmul
```

Each executable must support:

```bash
--verify
--warmup <N>
--runs <N>
--case <case_hash>
--list-cases
```

Minimum required example:

```bash
./vec_add --verify --warmup 10 --runs 50
```

## Correctness

When `--verify` is passed, the executable must compare GPU output against a CPU reference implementation.

The comparison method should be problem-specific and defined in code:

* exact match for integer outputs,
* `atol` / `rtol` for floating-point elementwise outputs,
* L2 relative error for large numerical outputs where appropriate.

The program must print a clear pass/fail result per test case.

Example output:

```text
[verify] [<hash>] <case_info>: PASS
[verify] [<hash>] <case_info>: PASS
```

On correctness failure, print:

* test case name,
* maximum absolute error,
* maximum relative error if applicable,
* index of first mismatch,
* expected value,
* actual value.

## Benchmarking

Only real benchmark runs must be measured. Warmup runs must not be included in timing.

Timing must use CUDA events around the kernel or measured kernel region:

```text
kernel<<<...>>>() // `--warmup` times
cudaEventRecord(start)
kernel<<<...>>>() // `--runs` times
cudaEventRecord(stop)
cudaEventSynchronize(stop)
cudaEventElapsedTime(...)
```

The measured time must exclude:

* host-side input generation,
* CPU reference computation,
* host-to-device copies unless the problem explicitly says otherwise,
* device-to-host copies unless the problem explicitly says otherwise,
* memory allocation/free.

The benchmark should report average kernel execution time per test case, normalized by `--runs`.

Example output:

```text
[bench] [<hash>] <case_info>  avg_ms=0.0031
[bench] [<hash>] <case_info>  avg_ms=0.0184
[bench] [<hash>] <case_info>  avg_ms=0.2279
[bench] geomean_ms=0.0235
```

The total score must be the geometric mean of average times across benchmarked test cases:

## CUDA error handling

All CUDA API calls and kernel launches must be checked.

After every kernel launch, check:

```cpp
cudaGetLastError()
```

For benchmark runs, synchronize appropriately so timing and error reporting are reliable.

## Build system

Use CMake.

Required targets:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Executables should be placed in:

```text
build/bin/
```

Recommended compiler flags:

* Release build by default,
* architecture should be configurable,
* avoid hardcoding a single compute capability.

Example:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCHITECTURES=native
```

If `native` is unavailable, provide a clear fallback.

## Code quality

The implementation should be simple, readable, and easy to extend.

Create shared utilities for:

* CUDA error checking,
* argument parsing,
* timing,
* test case registration,
* geometric mean calculation,
* CPU/GPU buffer management.

Avoid overengineering, but do not duplicate benchmark harness code across problems.

## Deliverables

The final project should include:

* CMake build system,
* shared benchmark/test harness,
* clear README.md with build, run, benchmark, and profiling instructions,
* clear AGENTS.md with more detailed info for agents to work and with explanation of how to add a new problem.

## Example command flow

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCHITECTURES=native
cmake --build build -j

./build/bin/vec_add --verify --warmup 10 --runs 50
./build/bin/vec_add --list-cases
./build/bin/vec_add --verify --case 17FA --warmup 10 --runs 100
```

## Acceptance criteria

The task is complete when:

1. The project builds successfully with CMake.
2. `vec_add`, `1d_conv` and `matvec` executables exist and runs.
3. `--verify`, `--warmup`, and `--runs` work.
4. CUDA event timing is used.
5. Warmups are excluded from reported timing.
6. Per-case average time is printed.
7. Total geomean time is printed.
8. Failed correctness checks produce useful diagnostics.
9. README explains how to add new problems.
10. AGENTS.md is clear and can be used for further development
