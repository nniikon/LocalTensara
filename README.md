# Tensara CUDA Practice Harness

This repository is a local CUDA development environment for LeetCode/Tensara-style
kernel practice. Each problem builds to a separate executable with deterministic test
cases, CPU reference verification, CUDA-event benchmark timing, and a geometric mean
score across benchmarked cases.

## Requirements

- NVIDIA GPU
- CUDA Toolkit with `nvcc`
- CMake 3.24 or newer
- A C++17-capable host compiler

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCHITECTURES=native
cmake --build build -j
```

Executables are written to `build/bin/`:

```text
build/bin/vec_add
build/bin/1d_conv
build/bin/matvec
```

`CUDA_ARCHITECTURES` is forwarded to CMake's CUDA architecture setting. Prefer
`native` on a local GPU machine. If `native` is unavailable with your CMake/CUDA
combination, pass an explicit architecture list that your toolkit supports, for
example:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCHITECTURES=89
```

For newer GPUs, use an architecture supported by the installed CUDA Toolkit.

## Run

Each executable supports the same flags:

```bash
./build/bin/vec_add --verify --warmup 10 --runs 50
./build/bin/vec_add --list-cases
./build/bin/vec_add --verify --case 17FA --warmup 10 --runs 100
```

Flags:

- `--verify`: run the CUDA solution once, copy output back, and compare against the CPU reference.
- `--warmup N`: run the solution `N` times before timing. Warmups are excluded from timing.
- `--runs N`: run the timed region `N` times. Reported `avg_ms` is normalized by this value.
- `--case HASH`: run one case by the hash printed by `--list-cases`.
- `--list-cases`: print available case hashes and sizes.

Example output:

```text
[verify] [ABCD] n=2^20 (1048576): PASS
[bench]  [ABCD] n=2^20 (1048576)  avg_ms=0.0312
[bench]  geomean_ms=0.0312
```

Correctness failures include the first mismatch, expected value, actual value,
maximum absolute error, and maximum relative error.

## Benchmarking Rules

Timing uses CUDA events around only the repeated `solution(...)` calls:

1. Allocate and initialize host/device memory.
2. Copy inputs to the GPU.
3. Optionally verify correctness.
4. Run warmups outside timing.
5. Record CUDA start event.
6. Run `solution(...)` `--runs` times.
7. Record and synchronize the CUDA stop event.

Host-side generation, CPU reference computation, memory allocation, host-to-device
copies, and device-to-host copies are excluded from the reported kernel timing.

## Profiling

Build in Release mode, then profile a single case to keep captures focused:

```bash
./build/bin/matvec --list-cases
nsys profile -o matvec_profile ./build/bin/matvec --case <HASH> --warmup 10 --runs 100
ncu --set full ./build/bin/vec_add --case <HASH> --warmup 10 --runs 100
```

Use `--verify` before profiling after kernel changes.

## Adding a Problem

1. Add the problem description under `task_desc/`.
2. Create `problems/<name>/main.cu` and `problems/<name>/kernel.cu`.
3. In `main.cu`, define the case list, deterministic input generation, CPU reference, and tolerance.
4. In `kernel.cu`, expose the expected C ABI:

   ```cpp
   extern "C" void solution(/* device pointers and sizes */) {
       // launch kernel(s)
       CUDA_CHECK_LAST();
   }
   ```

5. Register the executable in `CMakeLists.txt` with `add_tensara_problem`.
6. Build, list cases, verify, and benchmark:

   ```bash
   cmake --build build -j
   ./build/bin/<name> --list-cases
   ./build/bin/<name> --verify --warmup 10 --runs 50
   ```

Shared utilities live in `include/tensara/` and should be reused for CUDA error
handling, CLI parsing, timing, comparisons, case hashes, geometric mean, and device
buffer ownership.
