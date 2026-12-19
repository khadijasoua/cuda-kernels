#include <iostream>
#include <math.h>

__global__    //THIS CODE RUNS ON THE GPU

//KERNEL THAT SET EVERY Y TO 2X+1 ON THE GPU
void scale(int n, float *x, float *y)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = index; i < n; i += stride)
    y[i] = 2 * x[i] + 1;
}

int main(void)
{
  //SIZE
  int N = 1 << 20;

  //MAKING MEMORY
  float *x, *y;
  cudaMallocManaged(&x, N * sizeof(float));
  cudaMallocManaged(&y, N * sizeof(float));

  //FILLING THE DATA
  for (int i = 0; i < N; i++) {
    x[i] = 1.0f;
    y[i] = 0.0f;
  }

  //SEND X AND Y TO THE GPU BEFORE KERNEL STARTS
  cudaMemLocation loc;
  loc.type = cudaMemLocationTypeDevice;
  loc.id = 0;
  cudaMemPrefetchAsync(x, N*sizeof(float), loc, 0, 0);
  cudaMemPrefetchAsync(y, N*sizeof(float), loc, 0, 0);

  //DO THE WORK
  scale<<<4096, 256>>>(N, x, y);
  cudaDeviceSynchronize();

  //CHECK
  float maxError = 0.0f;
  for (int i = 0; i < N; i++)
    maxError = fmax(maxError, fabs(y[i] - 3.0f));
  std::cout << "Max error: " << maxError << std::endl;

  //FREEING MEMORY
  cudaFree (x);
  cudaFree (y);

  return 0;
}
