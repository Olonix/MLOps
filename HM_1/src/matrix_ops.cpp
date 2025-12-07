#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <stdexcept>
#include <iostream>

namespace py = pybind11;

py::array_t<double> cholesky(py::array_t<double> input_matrix) {
    auto buf = input_matrix.request();

    if (buf.ndim != 2)
        throw std::runtime_error("Input must be a 2D matrix");
    
    if (buf.shape[0] != buf.shape[1])
        throw std::runtime_error("Input matrix must be square");

    size_t N = buf.shape[0];

    auto result = py::array_t<double>({N, N});
    auto res_buf = result.request();
    
    double* ptr_in = static_cast<double*>(buf.ptr);
    double* ptr_out = static_cast<double*>(res_buf.ptr);

    std::fill(ptr_out, ptr_out + N * N, 0.0);

    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j <= i; j++) {
            double sum = 0.0;
            
            for (size_t k = 0; k < j; k++) {
                sum += ptr_out[i * N + k] * ptr_out[j * N + k];
            }

            if (i == j) {
                double val = ptr_in[i * N + i] - sum;
                if (val <= 0) {
                    throw std::runtime_error("Matrix is not positive definite");
                }
                ptr_out[i * N + j] = std::sqrt(val);
            } else {
                ptr_out[i * N + j] = (1.0 / ptr_out[j * N + j]) * (ptr_in[i * N + j] - sum);
            }
        }
    }

    return result;
}

PYBIND11_MODULE(matrix_ops, m) {
    m.doc() = "Cholesky decomposition module";
    m.def("cholesky", &cholesky, "Calculate Cholesky decomposition L of matrix A (A = L * L.T)");
}