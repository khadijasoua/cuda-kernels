# 02 · Grayscale filter

> My first 2D kernel. Turns a color photo black and white with one GPU thread per pixel:
> **1.25 ms on the CPU → 0.017 ms on a Tesla T4 (~70×)**. Built step by step, CPU first,
> then GPU, then prefetch, together with a friend.

Each pixel's gray value is a weighted mix of its colors (the standard luminance formula):

```
gray = 0.299·R + 0.587·G + 0.114·B
```

Green counts most because our eyes are most sensitive to it. The weights add up to 1, so
the result always fits in 0–255.

**Setup:** Tesla T4 (Google Colab) · CUDA 13.0 · Nsight Systems · 750 × 750 photo ·
images loaded and saved with [stb_image](https://github.com/nothings/stb)

## Results

| Step | Code | Time |
|---|---|---|
| CPU, `g++ -O2` | [1_cpu.cpp](steps/1_cpu.cpp) | 1.25 ms |
| GPU, one thread per pixel | [2_gpu.cu](steps/2_gpu.cu) | 1.20 ms |
| GPU, + prefetch | [3_gpu_prefetch.cu](steps/3_gpu_prefetch.cu) | **0.017–0.021 ms** |

This time the CPU baseline is built with `-O2`, so the comparison is fair (lesson from 01).

## What's new compared to 01

### 2D indexing
An image is a grid, so threads are launched as a 2D grid of 16 × 16 blocks. `.x` is across
(columns), `.y` is down (rows):

```cpp
int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;
```

### A 2D image is a 1D list in memory
The photo is stored row after row, with 3 bytes (R, G, B) per pixel. So a pixel's place
in the list is `i = row * width + col`, and its colors start at `3 * i`. The gray image has
one byte per pixel, so it's just `gray[i]`.

### Bounds check and rounding up
A 750-pixel-wide photo doesn't divide evenly into 16-wide blocks. Rounding up,
`(750 + 15) / 16 = 47` blocks, gives 752 threads across, so 2 threads per row land outside
the image. The bounds check makes them do nothing:

```cpp
if (col < width && row < height) { ... }
```

A few idle threads cost almost nothing. Missing the last pixels would be a bug.

## What I found

### Without prefetch, the GPU only tied the CPU
The first GPU version took 1.2 ms, the same as the CPU. The photo was copied into managed
memory on the CPU side, so the GPU fetched it page by page while the kernel ran. Prefetching
both buffers before the launch took it to 0.017 ms. Same lesson as 01, confirmed on a second
kernel.

### I timed the wrong file (again)
The prefetch version first showed no improvement. The reason: I'd written
`gray_prefetch.cu` but was still compiling `gray.cu`. The giveaway was in the `nsys` output:
no `cudaMemPrefetchAsync` call at all. Now I check the profiler shows the calls I expect
before trusting a time.

### Not as close to the memory limit as vector add
Each pixel reads 3 bytes and writes 1: 750 × 750 × 4 ≈ 2.25 MB in ~0.017 ms ≈ **130 GB/s**,
about 40% of the T4's ~320 GB/s. Vector add reached ~85%. Two likely reasons: the image is
small, so the kernel is very short and fixed overhead weighs more, and each thread reads 3
separate single bytes, which uses memory less efficiently than reading whole 4-byte floats.

## Takeaways
- Map 2D data to a 2D grid of threads: `.x` for columns, `.y` for rows.
- Round the number of blocks up, and bounds-check every thread.
- Prefetch managed memory before the kernel, or the GPU waits on PCIe.
- Check the profiler output matches the code you think you're running.

## Run it (Colab)

```bash
wget -q https://raw.githubusercontent.com/nothings/stb/master/stb_image.h
wget -q https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h
# put any photo next to the code as photo.jpg, then:
nvcc -arch=sm_75 steps/3_gpu_prefetch.cu -o gray && nsys profile --stats=true ./gray
```

The result is saved as `gray.png`.
