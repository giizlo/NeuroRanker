
#include "neural_ranker.h"
#include <fstream>
#include <cmath>

static double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

NeuralRanker::NeuralRanker(int inputSize) {
    W = Eigen::VectorXd::Random(inputSize * 2);
    b = 0.0;
}

double NeuralRanker::forward(const Eigen::VectorXd& q, const Eigen::VectorXd& d) {
    Eigen::VectorXd x(q.size() + d.size());
    x << q, d;
    return sigmoid(W.dot(x) + b);
}

void NeuralRanker::trainStep(const Eigen::VectorXd& q,
                            const Eigen::VectorXd& d,
                            double label,
                            double lr) {
    Eigen::VectorXd x(q.size() + d.size());
    x << q, d;
    double y = sigmoid(W.dot(x) + b);
    double grad = y - label;
    W -= lr * grad * x;
    b -= lr * grad;
}

void NeuralRanker::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    int size = W.size();
    out.write(reinterpret_cast<const char*>(&size), sizeof(int));
    out.write(reinterpret_cast<const char*>(W.data()), size * sizeof(double));
    out.write(reinterpret_cast<const char*>(&b), sizeof(double));
}

bool NeuralRanker::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    int size;
    in.read(reinterpret_cast<char*>(&size), sizeof(int));
    W.resize(size);
    in.read(reinterpret_cast<char*>(W.data()), size * sizeof(double));
    in.read(reinterpret_cast<char*>(&b), sizeof(double));
    return true;
}
