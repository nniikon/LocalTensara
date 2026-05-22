# 1D Convolution

**Difficulty:** Easy

Perform 1D convolution between an input signal and a kernel with zero padding and centered kernel.

Let:

$$
r = \frac{K - 1}{2}
$$

Out-of-bounds accesses to `A` are treated as zero.

$$
C[i] = \sum_{j=0}^{K-1} A[i + j - r] \cdot B[j]
$$

The convolution operation slides the kernel over the input signal, computing the sum of element-wise multiplications at each position. Zero padding is used at the boundaries.

## Input

* Vector `A` of size `N` (input signal)
* Vector `B` of size `K` (convolution kernel)

## Output

* Vector `C` of size `N` (convolved signal)

## Notes

* `K` is odd and smaller than `N`
* Use zero padding at the boundaries where the kernel extends beyond the input signal
* The kernel is centered at each position, with `(K - 1) / 2` elements on each side
* Output size is `N` (same as input) due to padding
* This matches PyTorch:

```python
torch.nn.functional.conv1d(..., padding=K//2)
```

(cross-correlation; kernel is not flipped)

* This problem is adapted from KernelBench

## Test Case Sizes

* `N = 65536`, `K = 8191`
* `N = 32768`, `K = 8191`
* `N = 131072`, `K = 8191`
* `N = 524288`, `K = 8191`

## Expected Code

```cpp
#include <cuda_runtime.h>

// Note: A, B, C are device pointers
extern "C" void solution(const float* A, const float* B, float* C, size_t N, size_t K) {
    // ...
}
```
