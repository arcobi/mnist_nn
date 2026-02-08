cmake_minimum_required(VERSION 3.10)
project(MNIST_Classifier)

# Use C++20 or C++23 for modern features
set(CMAKE_CXX_STANDARD 20)

# Optimization: VERY IMPORTANT for Eigen performance
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")



# Tell CMake where Eigen headers are
include_directories(external/eigen)
include_directories(include)
# Gather all source files
file(GLOB SOURCES "src/*.cpp")

add_executable(mnist_app ${SOURCES})

