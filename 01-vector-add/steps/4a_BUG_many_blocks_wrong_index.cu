// Step 4a: THE BUG I HIT.  Max error: 302 (and slow, ~62 ms).
// I changed the launch to 4,096 blocks but kept the old index from step 3.
// Every block thinks it owns the whole array -> each element gets added thousands of
// times, and threads overwrite each other's writes at the same moment (race condition).
// Kept on purpose to show what goes wrong. See 4_gpu_many_blocks.cu for the fix.
#include <iostream>
#include <math.h>

__global__
void add(int n, float *x, float *y)
{
  int index  = threadIdx.x;        // BUG: ignores which block I'm in
  int stride = blockDim.x;         // BUG: jumps by 256, not by all threads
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

  add<<<4096, 256>>>(N, x, y);
  cudaDeviceSynchronize();

  float maxError = 0.0f;
  for (int i = 0; i < N; i++)
    maxError = fmax(maxError, fabs(y[i] - 3.0f));
  std::cout << "Max error: " << maxError << std::endl;

  cudaFree(x);
  cudaFree(y);
  return 0;
}
