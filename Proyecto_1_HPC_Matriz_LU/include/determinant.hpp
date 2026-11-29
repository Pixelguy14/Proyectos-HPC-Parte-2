#ifndef DETERMINANT_HPP
#define DETERMINANT_HPP

#include "matrix.hpp"
#include <string>

/**
 * @brief Resultado del calculo de det(A) a partir de la diagonal de U.
 *
 * Para Doolittle (L unitaria inferior), det(A) = det(U) = prod U(i,i).
 * value es el producto con signo; sign es el signo
 * (+1, -1, o 0 si la matriz es singular). Cuando desborda a
 * +-inf, `sign` sigue siendo util para inspeccionar el resultado.
 */
struct DeterminantResult {
    double value;   // det(A) con signo
    int sign;       // +1, -1, o 0 si singular

    void print(const std::string& label = "Determinante") const;
};

/**
 * @brief Calcula det(A) = prod_{i=1}^{n} U(i,i) con OpenMP.
 * @param[in] U            Matriz con la diagonal de la factorizacion LU.
 * @param[in] num_threads  Hilos OpenMP.
 * @return DeterminantResult{value, sign}.
 */
DeterminantResult calcular_determinante_omp(const Matrix& U, int num_threads = 4);

/**
 * @brief Version secuencial de referencia (num_threads = 1).
 */
DeterminantResult calcular_determinante_secuencial(const Matrix& U);

#endif // DETERMINANT_HPP
