// Step 3: one block of 256 threads, each takes every 256th element.  ~3 ms on a T4.
// Only 1 of the T4's 40 SMs is busy.
// Build: nvcc -arch=sm_75 3_gpu_256threads.cu -o step3 && nsys profile --stats=true ./step3
#include <iostream>
#include <math.h>

__global__
void add(int n, float *x, float *y)
{
  int index  = threadIdx.x;        // my number in the block (0..255)
  int stride = blockDim.x;         // 256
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

  add<<<1, 256>>>(N, x, y);
  cudaDeviceSynchronize();

  float maxError = 0.0f;
  for (int i = 0; i < N; i++)
    maxError = fmax(maxError, fabs(y[i] - 3.0f));
  std::cout << "Max error: " << maxError << std::endl;

  cudaFree(x);
  cudaFree(y);
  return 0;
}
