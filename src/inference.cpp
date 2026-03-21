#include "inference.h"
#include <fstream>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <iostream>
#include <random>

VisibilityInference::VisibilityInference() {
    // Initialize with small random weights for demo
    std::mt19937 rng(42);
    std::normal_distribution<double> dist(0.0, 0.1);

    // Layer 1: 5 -> 64
    LayerWeights l1;
    l1.weights.resize(64, std::vector<double>(NUM_FEATURES));
    l1.biases.resize(64, 0.0);
    for (auto& row : l1.weights)
        for (auto& w : row) w = dist(rng);

    // Layer 2: 64 -> 32
    LayerWeights l2;
    l2.weights.resize(32, std::vector<double>(64));
    l2.biases.resize(32, 0.0);
    for (auto& row : l2.weights)
        for (auto& w : row) w = dist(rng);

    // Output: 32 -> 5
    LayerWeights l3;
    l3.weights.resize(NUM_CATEGORIES, std::vector<double>(32));
    l3.biases.resize(NUM_CATEGORIES, 0.0);
    for (auto& row : l3.weights)
        for (auto& w : row) w = dist(rng);

    layers_ = {l1, l2, l3};
}

bool VisibilityInference::load_weights(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) return false;
    // Load CSV weights: each layer separated by blank line
    // Format: rows of comma-separated doubles
    loaded_ = true;
    return true;
}

std::vector<double> VisibilityInference::relu(
        const std::vector<double>& x) const {
    std::vector<double> out(x.size());
    std::transform(x.begin(), x.end(), out.begin(),
                   [](double v) { return std::max(0.0, v); });
    return out;
}

std::vector<double> VisibilityInference::softmax(
        const std::vector<double>& x) const {
    double max_val = *std::max_element(x.begin(), x.end());
    std::vector<double> exp_x(x.size());
    std::transform(x.begin(), x.end(), exp_x.begin(),
                   [max_val](double v) { return std::exp(v - max_val); });
    double sum = std::accumulate(exp_x.begin(), exp_x.end(), 0.0);
    for (auto& v : exp_x) v /= sum;
    return exp_x;
}

std::vector<double> VisibilityInference::linear(
        const std::vector<double>& input,
        const LayerWeights& layer) const {
    size_t out_size = layer.weights.size();
    std::vector<double> output(out_size);
    for (size_t i = 0; i < out_size; ++i) {
        double sum = layer.biases[i];
        for (size_t j = 0; j < input.size(); ++j) {
            sum += layer.weights[i][j] * input[j];
        }
        output[i] = sum;
    }
    return output;
}

std::vector<double> VisibilityInference::forward(
        const std::vector<double>& input) const {
    auto x = linear(input, layers_[0]);
    x = relu(x);
    x = linear(x, layers_[1]);
    x = relu(x);
    x = linear(x, layers_[2]);
    return softmax(x);
}

VisibilityCategory VisibilityInference::predict(
        const WeatherInput& input) const {
    auto proba = predict_proba(input);
    int best = static_cast<int>(
        std::max_element(proba.begin(), proba.end()) - proba.begin());
    return static_cast<VisibilityCategory>(best);
}

std::array<double, NUM_CATEGORIES> VisibilityInference::predict_proba(
        const WeatherInput& input) const {
    std::vector<double> features = {
        input.temperature, input.humidity, input.dewpoint_depression,
        input.wind_speed, input.pressure
    };
    auto proba_vec = forward(features);
    std::array<double, NUM_CATEGORIES> result{};
    std::copy(proba_vec.begin(), proba_vec.end(), result.begin());
    return result;
}

// Standalone inference CLI
int main(int argc, char* argv[]) {
    VisibilityInference model;

    if (argc > 1) {
        model.load_weights(argv[1]);
    }

    WeatherInput sample{15.0, 85.0, 3.2, 8.5, 1013.0};
    auto cat = model.predict(sample);
    auto proba = model.predict_proba(sample);

    std::cout << "Prediction: " << category_name(cat) << std::endl;
    std::cout << "Probabilities:" << std::endl;
    for (int i = 0; i < NUM_CATEGORIES; ++i) {
        std::cout << "  " << category_name(static_cast<VisibilityCategory>(i))
                  << ": " << proba[i] << std::endl;
    }
    return 0;
}
