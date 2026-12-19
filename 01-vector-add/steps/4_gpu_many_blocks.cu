// Step 4: the fix. Every thread gets a unique element using its block number too.
// Max error: 0, but ~4.3 ms: slower than step 3, because the GPU waits for data
// to arrive over PCIe (unified memory moves pages only when a thread first touches them).
// Build: nvcc -arch=sm_75 4_gpu_many_blocks.cu -o step4 && nsys profile --stats=true ./step4
#include <iostream>
#include <math.h>

__global__
void add(int n, float *x, float *y)
{
  int index  = blockIdx.x * blockDim.x + threadIdx.x;  // my global position
  int stride = blockDim.x * gridDim.x;                 // total threads
  for (int i = index; i < n; i += stride)
    y[i] = x[i] + y[i];
}

int main(void)
{
  int N = 1 << 20;
  float *x, *y;
  cudaMallocManaged(&x, N * sizeof(float));
  cudaMallocManaged(&y, N * sizeof(float));

  for (int i = 0; i < N; i++) { x[i] = 1.0f; y[i] = 2.0f; }

  int blockSize = 256;
  int numBlocks = (N + blockSize - 1) / blockSize;     // 4,096 (rounded up)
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
