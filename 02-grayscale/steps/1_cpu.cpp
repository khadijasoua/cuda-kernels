#include <iostream>
#include <math.h>
#include <chrono>
// IMAGE LIBRARY: LETS US LOAD AND SAVE PHOTOS
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

//FUNC THAT TURNS A COLORED IMAGE TO BLACK AND WHITE
void to_gray(const unsigned char *rgb, unsigned char *gray, int width, int height)
{
 for(int row = 0; row < height; row++)
  for(int col = 0; col < width; col++) {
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

  //MAKING MEMORY FOR THE GRAY IMAGE
  unsigned char *gray = new unsigned char[width * height];

  //DOING THE WORK WITH TIMER AROUND IT
  auto start = std::chrono::high_resolution_clock::now();
  to_gray(rgb, gray, width, height);
  auto end = std::chrono::high_resolution_clock::now();

  double ms = std::chrono::duration<double, std::milli>(end - start).count();
  std::cout << "CPU time: " << ms << " ms" << std::endl;

  //SAVING THE GRAY PICTURE
  stbi_write_png("gray.png", width, height, 1, gray, width); // save: (file name, width, height, channels, data, bytes per row = width * channels)

  //FREEING MEMORY
  stbi_image_free(rgb);
  delete[] gray;

  return 0;
}
