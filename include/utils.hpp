#ifndef UTILS
#define UTILS

#include <Eigen/Dense>
#include <string>

Eigen::MatrixXd load_mnist_labels(const std::string &path);

Eigen::MatrixXd load_mnist_images(const std::string &path);
#endif
