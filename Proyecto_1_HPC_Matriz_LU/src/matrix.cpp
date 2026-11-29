#include "matrix.hpp"
#include <omp.h>
#include <algorithm>

/**
 * @file matrix.cpp
 * @brief Contenedor Matrix: generador aleatorio, producto paralelo y
 *        norma de Frobenius para validacion.
 */

Matrix Matrix::random(int n, double min_val, double max_val, unsigned int seed, bool strictly_dominant) {
    Matrix M(n, n);
    std::mt19937_64 rng(seed); // Generador de numeros aleatorios de 64 bits
    std::uniform_real_distribution<double> dist(min_val, max_val);

    for (int i = 0; i < n; ++i) {
        double row_sum = 0.0;
        for (int j = 0; j < n; ++j) {
            double val = dist(rng);
            M(i, j) = val;
            if (i != j) {
                row_sum += std::abs(val); // Suma de los valores absolutos de la fila i, excluyendo la diagonal
            }
        }
        if (strictly_dominant) {
            double sign = (M(i, i) >= 0.0) ? 1.0 : -1.0;
            M(i, i) = sign * (row_sum + std::abs(dist(rng)) + 1.0); // Asegura que la diagonal sea mayor que la suma de los valores absolutos de la fila
        }
    }
    return M;
}

Matrix Matrix::multiplicar(const Matrix& A, const Matrix& B, int num_threads) {
    if (A.cols != B.rows) {
        throw std::invalid_argument("Dimensiones incompatibles para multiplicacion de matrices");
    }
    Matrix C(A.rows, B.cols, 0.0);

    // Transposicion de B: O(n^2), despreciable frente a O(n^3) del producto,
    // y convierte el acceso B(k,j) stride en acceso contiguo Bt(j,k).
    Matrix Bt(B.cols, B.rows);
    #pragma omp parallel for collapse(2) num_threads(num_threads) schedule(static)
    for (int i = 0; i < B.rows; ++i) {
        for (int j = 0; j < B.cols; ++j) {
            Bt(j, i) = B(i, j); // Transpone B para mejorar la localidad de referencia en el producto
        }
    }

    #pragma omp parallel for collapse(2) num_threads(num_threads) schedule(static)
    for (int i = 0; i < A.rows; ++i) {
        for (int j = 0; j < B.cols; ++j) {
            double sum = 0.0;
            for (int k = 0; k < A.cols; ++k) {
                sum += A(i, k) * Bt(j, k); // Acceso contiguo a Bt(j,k) para mejorar la localidad de referencia
            }
            C(i, j) = sum;
        }
    }
    return C;
}

double Matrix::frobenius_norm_diff(const Matrix& A, const Matrix& B) {
    if (A.rows != B.rows || A.cols != B.cols) {
        throw std::invalid_argument("Dimensiones incompatibles para calcular diferencia de matrices");
    }
    double sum_sq = 0.0;
    size_t total = static_cast<size_t>(A.rows) * A.cols;

    #pragma omp parallel for reduction(+:sum_sq) schedule(static)
    for (size_t idx = 0; idx < total; ++idx) {
        double diff = A.data[idx] - B.data[idx];
        sum_sq += diff * diff; // Suma de los cuadrados de las diferencias para calcular la norma de Frobenius
    }
    return std::sqrt(sum_sq);
}

void Matrix::print(const std::string& name, int max_rows, int max_cols) const {
    if (!name.empty()) {
        std::cout << "--- " << name << " (" << rows << "x" << cols << ") ---\n";
    }
    int pr_rows = std::min(rows, max_rows);
    int pr_cols = std::min(cols, max_cols);

    for (int i = 0; i < pr_rows; ++i) {
        std::cout << "[ ";
        for (int j = 0; j < pr_cols; ++j) {
            std::cout << std::setw(11) << std::setprecision(4) << std::fixed << (*this)(i, j) << " ";
        } // Imprime los elementos de la fila i hasta max_cols
        if (cols > max_cols) std::cout << "... ";
        std::cout << "]\n";
    }
    if (rows > max_rows) {
        std::cout << "[ ... (" << (rows - max_rows) << " filas restantes) ... ]\n";
    }
    std::cout << std::endl;
}
