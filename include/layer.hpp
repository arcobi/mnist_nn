#ifndef LAYER
#define LAYER

#include "Eigen/Core"
#include <Eigen/Dense>

Eigen::VectorXd relu(const Eigen::VectorXd &z);

Eigen::VectorXd softmax(const Eigen::VectorXd &z);

struct Layer {
  Eigen::MatrixXd W;
  Eigen::VectorXd b;
  Eigen::VectorXd z;
  Eigen::VectorXd a;

  Eigen::VectorXd forward(const Eigen::VectorXd &input,
                          bool is_softmax = false);

  Eigen::VectorXd backward(const Eigen::VectorXd &input,
                           const Eigen::VectorXd &prev_activation);

  Eigen::MatrixXd dW;
  Eigen::VectorXd db;

  Eigen::VectorXd da;
  Eigen::VectorXd last_input;

  void update_params(double learning_rate);

  Layer(int in_size, int out_size);

  const Eigen::VectorXd &get_activations() const { return a; }
  const Eigen::VectorXd &get_last_input() const { return last_input; }
  const Eigen::MatrixXd &get_weights() const { return W; }
  const Eigen::VectorXd &get_activation_derivative() const { return da; }
};
#endif
