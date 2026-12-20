#include <iostream>
#include <math.h>
#include <chrono>
// IMAGE LIBRARY: LETS US LOAD AND SAVE PHOTOS
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <cstring>

__global__    //THIS CODE RUNS ON THE GPU

//KERNEL THAT TURNS A COLORED IMAGE TO BLACK AND WHITE ON THE GPU
void to_gray(const unsigned char *rgb, unsigned char *gray, int width, int height)
{
 int col = blockIdx.x * blockDim.x + threadIdx.x;
 int row = blockIdx.y * blockDim.y + threadIdx.y;

 if (col < width && row < height) {
    int i = row * width + col;          // pixel's place in the list
    unsigned char r = rgb[3*i];         // its red
    unsigned char g = rgb[3*i + 1];     // its green
    unsigned char b = rgb[3*i + 2];     // its blue
    gray[i] = 0.299f*r + 0.587f*g + 0.114f*b;
  }
}

int main(void)
{
  //LOADING THE PHOTO
  int width, height, channels;
  unsigned char *rgb = stbi_load("photo.jpg", &width, &height, &channels, 3);
  if (!rgb) { std::cout << "Could not load photo.jpg" << std::endl; return 1; }

  //MAKING MEMORY THAT BOTH CPU AND GPU CAN USE
  unsigned char *d_rgb, *d_gray;
  cudaMallocManaged(&d_rgb, width * height * 3);
  cudaMallocManaged(&d_gray, width * height);

  //COPYING THE PHOTO INTO THE SHARED MEMORY
  memcpy(d_rgb, rgb, width * height * 3);

  //PREFETCHING THE DATA TO GPU
  cudaMemLocation loc;
  loc.type = cudaMemLocationTypeDevice;
  loc.id = 0;
  cudaMemPrefetchAsync(d_rgb, width * height * 3, loc, 0, 0);
  cudaMemPrefetchAsync(d_gray, width * height, loc, 0, 0);

  // DOING THE WORK ON THE GPU
  dim3 threads(16, 16);
  dim3 blocks((width + 15) / 16, (height + 15) / 16);
  to_gray<<<blocks, threads>>>(d_rgb, d_gray, width, height);
  cudaDeviceSynchronize();

  //SAVING THE GRAY PICTURE
  stbi_write_png("gray.png", width, height, 1, d_gray, width);

  //FREEING MEMORY
  stbi_image_free(rgb);
  cudaFree(d_rgb);
  cudaFree(d_gray);

  return 0;
}
