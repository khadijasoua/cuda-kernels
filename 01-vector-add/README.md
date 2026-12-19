# 01 · Vector add

> My first CUDA kernel. I took vector add from **95 ms to 0.046 ms** on a Tesla T4
> (~2,000×), found and fixed a race condition along the way, and showed the final kernel
> runs at **~85% of the T4's memory bandwidth**.

`y[i] = x[i] + y[i]` for 1,048,576 floats. The math is trivial on purpose: the same small
operation on every element is the pattern behind bias adds and activations in neural networks.

Starting point: Mark Harris's NVIDIA blog post
[An Even Easier Introduction to CUDA](https://developer.nvidia.com/blog/even-easier-introduction-cuda/).
The measurements, the bug and the analysis below are my own.

**Setup:** Tesla T4 (Google Colab) · CUDA 13.0 · Nsight Systems

## Results

| Step | Code | Launch | Kernel time | What changed |
|---|---|---|---|---|
| 1 | [CPU baseline](steps/1_cpu.cpp) | — | — | Correct reference |
| 2 | [1 thread](steps/2_gpu_1thread.cu) | `<<<1, 1>>>` | 95 ms | Loop moved to the GPU |
| 3 | [1 block](steps/3_gpu_256threads.cu) | `<<<1, 256>>>` | 3 ms | 256 threads, 1 of 40 SMs busy |
| 4a | [the bug](steps/4a_BUG_many_blocks_wrong_index.cu) | `<<<4096, 256>>>` | 62 ms, **wrong** | `Max error: 302` |
| 4 | [many blocks](steps/4_gpu_many_blocks.cu) | `<<<4096, 256>>>` | 4.3 ms | One thread per element |
| 5 | [+ prefetch](steps/5_gpu_prefetch.cu) | `<<<4096, 256>>>` | **0.046 ms** | Data on the GPU before launch |

## What I found

### A race condition: `Max error: 302`
Scaling from 1 block to 4,096, I changed the launch but kept the old index,
`index = threadIdx.x`. Every block then processed the *whole* array, so each element was
updated by thousands of threads, many at the same moment, overwriting each other's writes.
That's why the error was an arbitrary 302, not a clean multiple. The fix is a global index:

```cpp
int index  = blockIdx.x * blockDim.x + threadIdx.x;
int stride = blockDim.x * gridDim.x;
```

The correctness check caught it. I check the result before I trust any timing.

### More blocks made it *slower*: 3 ms → 4.3 ms
Using the whole GPU should have been faster. The kernel wasn't doing the adding slowly. It
was **waiting for data**. With `cudaMallocManaged`, pages only migrate to the GPU when a
thread first touches them, over PCIe. Thousands of threads faulting at once stalled the
kernel. Prefetching the arrays before launch (`cudaMemPrefetchAsync`) took it to
**0.046 ms, about 100× faster**.

*(CUDA 13 changed `cudaMemPrefetchAsync` to take a `cudaMemLocation`, so the blog's
original call no longer compiles. Updated in step 5.)*

### The kernel is memory-bound
Each element is read twice and written once: 3 × 4 MB ≈ 12.6 MB in 0.046 ms ≈ **270 GB/s**,
against the T4's ~320 GB/s peak (**~85%**). One addition per 12 bytes moved means memory
speed, not compute, sets the limit.

## Rewritten from scratch: `y = 2x + 1`

To check I really understood it, I wrote a new kernel myself, step by step, without
copying: `y[i] = 2 * x[i] + 1`. Code in [`rewrite-from-scratch/`](rewrite-from-scratch/).

| Step | Code | Time |
|---|---|---|
| CPU (`g++`, no optimization flags) | [1_cpu.cpp](rewrite-from-scratch/1_cpu.cpp) | 3.8 ms |
| GPU, 1 thread | [2_gpu_1thread.cu](rewrite-from-scratch/2_gpu_1thread.cu) | 92 ms |
| GPU, 1 block of 256 | [3_gpu_256threads.cu](rewrite-from-scratch/3_gpu_256threads.cu) | 3.5 ms |
| GPU, 4,096 blocks | [4_gpu_many_blocks.cu](rewrite-from-scratch/4_gpu_many_blocks.cu) | 3.0 ms |
| GPU, + prefetch | [5_gpu_prefetch.cu](rewrite-from-scratch/5_gpu_prefetch.cu) | **0.042 ms** |

Same pattern as vector add: the GPU only wins once there are enough threads *and* the data
is already on the GPU.

Two honest notes:
- **A typo that didn't break anything.** I first launched `<<<4069, 256>>>` instead of
  4,096 blocks, which is ~7,000 threads short of one per element. It still gave
  `Max error: 0`, because the **grid-stride loop** makes the threads that exist pick up
  the leftover elements. Fixed in the code here; the time barely changed.
- **The CPU baseline is unoptimized.** Built with `g++ -O2`, the same CPU loop is several
  times faster (well under 1 ms in a quick test). The GPU kernel still wins, but by less
  than the table suggests. That's the fair comparison to use.

## Takeaways
- Map every thread to a unique element, and verify that it is.
- Check correctness before trusting a time.
- Make sure the data is on the GPU before the kernel needs it.
- Know your limit: compare against the hardware's bandwidth, not just the previous version.

## Run it

```bash
nvcc -arch=sm_75 steps/5_gpu_prefetch.cu -o add && nsys profile --stats=true ./add
```

Use `-arch=sm_86` on an RTX A6000. The kernel time is in the `cuda_gpu_kern_sum` section.
