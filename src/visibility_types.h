#pragma once
#include <string>
#include <array>

enum class VisibilityCategory {
    CLEAR = 0,
    HAZE = 1,
    FOG = 2,
    HEAVY_FOG = 3,
    WHITEOUT = 4
};

constexpr int NUM_CATEGORIES = 5;
constexpr int NUM_FEATURES = 5;

inline std::string category_name(VisibilityCategory cat) {
    static const std::array<std::string, NUM_CATEGORIES> names = {
        "Clear", "Haze", "Fog", "Heavy_Fog", "Whiteout"
    };
    return names[static_cast<int>(cat)];
}

struct WeatherInput {
    double temperature;
    double humidity;
    double dewpoint_depression;
    double wind_speed;
    double pressure;
};
