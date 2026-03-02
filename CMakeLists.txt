cmake_minimum_required(VERSION 3.14)
project(VisibilityInference VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(inference src/inference.cpp)
target_include_directories(inference PRIVATE src)

enable_testing()
add_executable(test_inference tests/test_inference.cpp src/inference.cpp)
target_include_directories(test_inference PRIVATE src)
add_test(NAME InferenceTest COMMAND test_inference)
