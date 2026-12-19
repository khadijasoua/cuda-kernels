#include <iostream>
#include <math.h>
#include <chrono>

//FUNC THAT SET EVERY Y TO 2X+1
void scale(int n, float *x, float *y)
{
  for (int i = 0; i < n; i++)
    y[i] = 2 * x[i] + 1;
}

int main(void)
{
  //SIZE
  int N = 1 << 20;

  //MAKING MEMORY
  float *x = new float[N];
  float *y = new float[N];

  //FILLING THE DATA
  for (int i = 0; i < N; i++) {
    x[i] = 1.0f;
    y[i] = 0.0f;
  }

  auto start = std::chrono::high_resolution_clock::now();

  //DO THE WORK
  scale(N, x, y);

  auto end = std::chrono::high_resolution_clock::now();

  double ms = std::chrono::duration<double, std::milli>(end - start).count();
  std::cout << "CPU time: " << ms << " ms" << std::endl;

  //CHECK
  float maxError = 0.0f;
  for (int i = 0; i < N; i++)
    maxError = fmax(maxError, fabs(y[i] - 3.0f));
  std::cout << "Max error: " << maxError << std::endl;

  //FREEING MEMORY
  delete [] x;
  delete [] y;

  return 0;
}
