#include "Eigen/Core"
#include <Eigen/Dense>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <network.hpp>
#include <numeric>
#include <random>
#include <vector>

Network::Network(const std::vector<int> &topology, double learning_rate)
    : topology(topology), learning_rate(learning_rate) {

  for (size_t i = 0; i < topology.size() - 1; ++i) {
    layers.emplace_back(topology[i], topology[i + 1]);
  }
}

Eigen::VectorXd Network::predict(const Eigen::VectorXd &input) {
  return forward_pass(input);
}

Eigen::VectorXd Network::forward_pass(const Eigen::VectorXd &input) {

  Eigen::VectorXd current_activation = input;

  for (size_t i = 0; i < layers.size(); ++i) {
    bool is_last = (i == layers.size() - 1);
    current_activation = layers[i].forward(current_activation, is_last);
  }
  return current_activation;
}

void Network::backward_pass(const Eigen::VectorXd &target) {
  Eigen::VectorXd delta = layers.back().get_activations() - target;

  for (int i = layers.size() - 1; i >= 0; --i) {
    const Eigen::VectorXd &input_to_layer =
        (i == 0) ? layers[i].get_last_input() : layers[i - 1].get_activations();
    delta = layers[i].backward(delta, input_to_layer);

    if (i > 0) {
      delta = (layers[i].get_weights().transpose() * delta).array() *
              layers[i - 1].get_activation_derivative().array();
    }
  }
}

void Network::update_weights() {
  for (auto &layer : layers) {
    layer.update_params(learning_rate);
  }
}

double Network::train(const Eigen::MatrixXd &train_x,
                      const Eigen::MatrixXd &train_y, int epochs,
                      int batch_size) {
  std::vector<int> indices(train_x.rows());
  std::iota(indices.begin(), indices.end(), 0);
  std::mt19937 g(std::random_device{}());

  for (int epoch = 0; epoch < epochs; ++epoch) {
    std::shuffle(indices.begin(), indices.end(), g);
    double total_loss = 0;

    for (int i = 0; i < train_x.rows(); i += batch_size) {
      for (int j = i; j < std::min(i + batch_size, (int)train_x.rows()); ++j) {
        forward_pass(train_x.row(indices[j]));
        backward_pass(train_y.row(indices[j]));
      }
      update_weights();
    }
    std::cout << "Epoch " << epoch + 1
              << "Accuracy: " << evaluate(train_x, train_y) << std::endl;
  }
  return 0.0;
}

double Network::evaluate(const Eigen::MatrixXd &test_x,
                         const Eigen::MatrixXd &test_y) {
  int correct = 0;
  for (int i = 0; i < test_x.rows(); ++i) {
    Eigen::VectorXd pred = predict(test_x.row(i));
    int p_idx, t_idx;
    pred.maxCoeff(&p_idx);
    test_y.row(i).maxCoeff(&t_idx);
    if (p_idx == t_idx)
      correct++;
  }
  return (double)correct / test_x.rows();
}
