#include "layer.hpp"
#include "Eigen/Core"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

Layer::Layer(int in_size, int out_size) {
  W = Eigen::MatrixXd::Random(out_size, in_size) * 0.01;
  b = Eigen::VectorXd::Zero(out_size);

  dW = Eigen::MatrixXd::Zero(out_size, in_size);
  db = Eigen::VectorXd::Zero(out_size);
}

Eigen::VectorXd relu(const Eigen::VectorXd &z) {
  return z.unaryExpr([](double x) { return std::max(0.0, x); });
}

Eigen::VectorXd softmax(const Eigen::VectorXd &z) {
  Eigen::VectorXd exp_z = (z.array() - z.maxCoeff()).exp();
  return exp_z / exp_z.sum();
}

Eigen::VectorXd Layer::forward(const Eigen::VectorXd &input, bool is_softmax) {
  last_input = input;
  z = (W * input) + b;

  if (is_softmax) {
    a = softmax(z);

  } else {
    a = relu(z);

    da = z.unaryExpr([](double x) { return x > 0 ? 1.0 : 0.0; });
  }
  return a;
}

Eigen::VectorXd Layer::backward(const Eigen::VectorXd &delta,
                                const Eigen::VectorXd &prev_activation) {

  dW += delta * prev_activation.transpose();
  db += delta;
  return delta;
}

void Layer::update_params(double learning_rate) {
  W -= learning_rate * dW;
  b -= learning_rate * db;
  dW.setZero();
  db.setZero();
}
