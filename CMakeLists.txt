cmake_minimum_required(VERSION 3.10)
project(MNIST_Classifier)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

include_directories(external/eigen)
include_directories(include)

file(GLOB SOURCES "src/*.cpp")
add_executable(mnist_app ${SOURCES})

