#include <Eigen/Dense>
#include <fstream>
#include <iostream>
#include <vector>

// no need for batch loader as 60'000 images are:
// 60000 * 784 * 8 = 376 MB

int reverseInt(int i) {

  unsigned char c1, c2, c3, c4;
  c1 = i & 255;
  c2 = (i >> 8) & 255;
  c3 = (i >> 16) & 255;
  c4 = (i >> 24) & 255;
  return ((int)c1 << 24) + ((int)c2 << 16) + ((int)c3 << 8) + c4;
}

Eigen::MatrixXd load_mnist_images(const std::string &path) {

  std::ifstream file(path, std::ios::binary);
  if (!file.is_open())
    throw std::runtime_error("cannot load mnist images");

  int magic_number = 0, num_images = 0, rows = 0, cols = 0;

  file.read(reinterpret_cast<char *>(&magic_number), 4);
  file.read(reinterpret_cast<char *>(&num_images), 4);
  file.read(reinterpret_cast<char *>(&rows), 4);
  file.read(reinterpret_cast<char *>(&cols), 4);

  num_images = reverseInt(num_images);
  rows = reverseInt(rows);
  cols = reverseInt(cols);

  int image_size = rows * cols;
  Eigen::MatrixXd matrix(num_images, image_size);

  std::vector<unsigned char> buffer(image_size);

  for (int i = 0; i < num_images; ++i) {
    file.read(reinterpret_cast<char *>(buffer.data()), image_size);
    for (int j = 0; j < image_size; ++j) {
      matrix(i, j) = static_cast<double>(buffer[j]) / 255.0;
    }
  }
  return matrix;
}

Eigen::MatrixXd load_mnist_labels(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  int magic_number = 0, num_items = 0;

  file.read(reinterpret_cast<char *>(&magic_number), 4);
  file.read(reinterpret_cast<char *>(&num_items), 4);
  num_items = reverseInt(num_items);

  Eigen::MatrixXd labels = Eigen::MatrixXd::Zero(num_items, 10);

  for (int i = 0; i < num_items; ++i) {
    unsigned char label = 0;
    file.read(reinterpret_cast<char *>(&label), 1);
    labels(i, static_cast<int>(label)) = 1.0;
  }

  return labels;
}
