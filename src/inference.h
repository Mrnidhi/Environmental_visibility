#pragma once
#include "visibility_types.h"
#include <vector>
#include <string>
#include <array>

struct LayerWeights {
    std::vector<std::vector<double>> weights;
    std::vector<double> biases;
};

class VisibilityInference {
public:
    VisibilityInference();
    bool load_weights(const std::string& path);

    VisibilityCategory predict(const WeatherInput& input) const;
    std::array<double, NUM_CATEGORIES> predict_proba(const WeatherInput& input) const;

private:
    std::vector<double> forward(const std::vector<double>& input) const;
    std::vector<double> relu(const std::vector<double>& x) const;
    std::vector<double> softmax(const std::vector<double>& x) const;
    std::vector<double> linear(const std::vector<double>& input,
                               const LayerWeights& layer) const;

    std::vector<LayerWeights> layers_;
    bool loaded_ = false;
};
