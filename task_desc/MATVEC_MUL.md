# Matrix-Vector Multiplication

**Difficulty:** Easy

Perform multiplication of a matrix and a vector:

$$
C[i] = \sum_{k=0}^{K-1} A[i][k] \cdot B[k]
$$

## Input

- Matrix $A$ of size $M \times K$
- Vector $B$ of size $K \times 1$

## Output

- Vector $C = AB$ of size $M \times 1$

## Notes

- Matrix $A$ is stored in row-major order
- This problem is adapted from KernelBench

## Test Case Sizes

- $M = 4096,\ K = 4096$
- $M = 6144,\ K = 4096$
- $M = 7168,\ K = 4096$
- $M = 8192,\ K = 4096$
- $M = 9216,\ K = 4096$

## Expected Code

```cpp
#include <cuda_runtime.h>

// Note: input_a, input_b, output_c are device pointers
extern "C" void solution(const float* input_a, const float* input_b, float* output_c, size_t m, size_t k) {
    // ...
}
```
