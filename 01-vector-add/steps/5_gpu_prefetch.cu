// Step 5: prefetch the data to the GPU before the kernel starts.  0.046 ms on a T4.
// Based on Mark Harris, "An Even Easier Introduction to CUDA" (NVIDIA blog),
// updated for CUDA 13 (cudaMemPrefetchAsync now takes a cudaMemLocation).
//
// Build & time (T4):  nvcc -arch=sm_75 add.cu -o add_cuda && nsys profile --stats=true ./add_cuda
// (A6000: use -arch=sm_86)

#include <iostream>
#include <math.h>

__global__
void add(int n, float *x, float *y)
{
  int index  = blockIdx.x * blockDim.x + threadIdx.x;  // this thread's spot
  int stride = blockDim.x * gridDim.x;                 // total threads in the grid
  for (int i = index; i < n; i += stride)              // grid-stride loop
    y[i] = x[i] + y[i];
}

int main(void)
{
  int N = 1 << 20;
  float *x, *y;

  cudaMallocManaged(&x, N * sizeof(float));
  cudaMallocManaged(&y, N * sizeof(float));

  for (int i = 0; i < N; i++) {
    x[i] = 1.0f;
    y[i] = 2.0f;
  }

  // Move data to the GPU before the kernel, instead of page-faulting it over PCIe.
  cudaMemLocation loc;
  loc.type = cudaMemLocationTypeDevice;
  loc.id = 0;
  cudaMemPrefetchAsync(x, N * sizeof(float), loc, 0, 0);
  cudaMemPrefetchAsync(y, N * sizeof(float), loc, 0, 0);

  int blockSize = 256;
  int numBlocks = (N + blockSize - 1) / blockSize;
  add<<<numBlocks, blockSize>>>(N, x, y);
  cudaDeviceSynchronize();

  float maxError = 0.0f;
  for (int i = 0; i < N; i++)
    maxError = fmax(maxError, fabs(y[i] - 3.0f));
  std::cout << "Max error: " << maxError << std::endl;

  cudaFree(x);
  cudaFree(y);
  return 0;
}
