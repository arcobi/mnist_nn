#ifndef NETWORK
#define NETWORK

#include "layer.hpp"
#include <Eigen/Dense>
#include <string>
#include <vector>

class Network {
public:
  Network(const std::vector<int> &topology, double learning_rate);
  double train(const Eigen::MatrixXd &train_x, const Eigen::MatrixXd &train_y,
               int epochs, int batch_size);
  double evaluate(const Eigen::MatrixXd &test_x, const Eigen::MatrixXd &test_y);

  void save_weights(const std::string &filename);
  void load_weights(const std::string &filename);

  Eigen::VectorXd predict(const Eigen::VectorXd &input);

private:
  Eigen::VectorXd forward_pass(const Eigen::VectorXd &input);
  void backward_pass(const Eigen::VectorXd &target);
  void update_weights();

  std::vector<Layer> layers;
  double learning_rate;
  std::vector<int> topology;
};

#endif
