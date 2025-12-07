cmake_minimum_required(VERSION 3.15)
project(matrix_ops)

find_package(pybind11 REQUIRED)

pybind11_add_module(matrix_ops src/matrix_ops.cpp)

install(TARGETS matrix_ops DESTINATION .)