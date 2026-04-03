#include "../src/inference.h"
#include <cassert>
#include <iostream>
#include <cmath>
#include <numeric>

void test_prediction_returns_valid_category() {
    VisibilityInference model;
    WeatherInput input{15.0, 85.0, 3.2, 8.5, 1013.0};
    auto cat = model.predict(input);
    int val = static_cast<int>(cat);
    assert(val >= 0 && val < NUM_CATEGORIES);
    std::cout << "PASS: test_prediction_returns_valid_category" << std::endl;
}

void test_probabilities_sum_to_one() {
    VisibilityInference model;
    WeatherInput input{10.0, 90.0, 1.5, 5.0, 1010.0};
    auto proba = model.predict_proba(input);
    double sum = std::accumulate(proba.begin(), proba.end(), 0.0);
    assert(std::abs(sum - 1.0) < 1e-6);
    std::cout << "PASS: test_probabilities_sum_to_one" << std::endl;
}

void test_different_inputs_vary() {
    VisibilityInference model;
    WeatherInput clear{25.0, 30.0, 10.0, 5.0, 1020.0};
    WeatherInput foggy{5.0, 98.0, 0.5, 1.0, 1005.0};
    auto p1 = model.predict_proba(clear);
    auto p2 = model.predict_proba(foggy);
    bool differs = false;
    for (int i = 0; i < NUM_CATEGORIES; ++i) {
        if (std::abs(p1[i] - p2[i]) > 1e-6) differs = true;
    }
    assert(differs);
    std::cout << "PASS: test_different_inputs_vary" << std::endl;
}

int main() {
    test_prediction_returns_valid_category();
    test_probabilities_sum_to_one();
    test_different_inputs_vary();
    std::cout << "\nAll inference tests passed." << std::endl;
    return 0;
}
