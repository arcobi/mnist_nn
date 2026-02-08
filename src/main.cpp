#include "network.hpp"
#include "utils.hpp"
#include <iostream>

int main() {
  std::cout << "Loading MNIST data..." << std::endl;
  auto train_x = load_mnist_images("data/train-images-idx3-ubyte");
  auto train_y = load_mnist_labels("data/train-labels-idx1-ubyte");
  auto test_x = load_mnist_images("data/t10k-images-idx3-ubyte");
  auto test_y = load_mnist_labels("data/t10k-labels-idx1-ubyte");

  std::vector<int> topology = {784, 128, 10};
  double learning_rate = 0.01;
  Network nn(topology, learning_rate);

  std::cout << "Starting Training..." << std::endl;
  nn.train(train_x, train_y, 10, 32); // 10 epochs, batch size 32

  double accuracy = nn.evaluate(test_x, test_y);
  std::cout << "Final Test Accuracy: " << accuracy * 100 << "%" << std::endl;

  return 0;
}
