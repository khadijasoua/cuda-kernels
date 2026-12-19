// Step 2: same loop, now on the GPU, but with only ONE thread.  ~95 ms on a T4.
// Changes from step 1: __global__, cudaMallocManaged, <<<1, 1>>>, cudaDeviceSynchronize, cudaFree.
// Build: nvcc -arch=sm_75 2_gpu_1thread.cu -o step2 && nsys profile --stats=true ./step2
#include <iostream>
#include <math.h>

__global__                         // runs on the GPU
void add(int n, float *x, float *y)
{
  for (int i = 0; i < n; i++)      // one thread does all 1M additions
    y[i] = x[i] + y[i];
}

int main(void)
{
  int N = 1 << 20;
  float *x, *y;
  cudaMallocManaged(&x, N * sizeof(float));   // memory CPU and GPU can both reach
  cudaMallocManaged(&y, N * sizeof(float));

  for (int i = 0; i < N; i++) { x[i] = 1.0f; y[i] = 2.0f; }

  add<<<1, 1>>>(N, x, y);          // 1 block, 1 thread
  cudaDeviceSynchronize();         // CPU waits for the GPU

  float maxError = 0.0f;
  for (int i = 0; i < N; i++)
    maxError = fmax(maxError, fabs(y[i] - 3.0f));
  std::cout << "Max error: " << maxError << std::endl;

  cudaFree(x);
  cudaFree(y);
  return 0;
}
