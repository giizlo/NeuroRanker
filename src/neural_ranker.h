
#pragma once
#include <Eigen/Dense>
#include <string>

class NeuralRanker {
public:
    NeuralRanker(int inputSize);
    double forward(const Eigen::VectorXd& q, const Eigen::VectorXd& d);
    void trainStep(const Eigen::VectorXd& q,
                   const Eigen::VectorXd& d,
                   double label,
                   double lr);

    void save(const std::string& path) const;
    bool load(const std::string& path);

private:
    Eigen::VectorXd W;
    double b;
};
