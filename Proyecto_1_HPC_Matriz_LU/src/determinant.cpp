#include "determinant.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <omp.h>

/**
 * @file determinant.cpp
 * @brief det(A) = prod U(i,i) para A = L*U con L unitaria (Doolittle).
 *
 * La función calcular_determinante_omp() calcula el determinante 
 * de una matriz triangular superior U obtenida de la factorización LU 
 * de una matriz A. El determinante se calcula como el producto de los 
 * elementos de la diagonal de U. Se utiliza OpenMP para paralelizar 
 * el cálculo del producto de los elementos de la diagonal, 
 * y se maneja el signo del determinante y la detección de matrices 
 * singulares (cuando algún elemento de la diagonal es cero).
 */

void DeterminantResult::print(const std::string& label) const {
    std::cout << "=== " << label << " ===\n";
    std::cout << "  Signo:  " << (sign > 0 ? "+1" : (sign < 0 ? "-1" : "0")) << "\n";
    std::cout << "  Valor:  " << std::setprecision(10) << value << "\n";
}

DeterminantResult calcular_determinante_omp(const Matrix& U, int num_threads) {
    const int n = U.rows;
    DeterminantResult res;
    res.value = 1.0;
    res.sign = 1;

    if (n == 0) return res;

    double direct = 1.0;
    int zero_count = 0;
    int negative_count = 0;

    // Paraleliza el cálculo del producto de la diagonal y el conteo de ceros y negativos
    #pragma omp parallel for reduction(*:direct) \
                             reduction(+:zero_count, negative_count) \
                             num_threads(num_threads) schedule(static)
    for (int i = 0; i < n; ++i) {
        const double diag = U(i, i);
        if (std::abs(diag) < 1e-15) { // Se considera como cero para evitar problemas de precisión
            zero_count += 1;
        } else {
            if (diag < 0.0) {
                negative_count += 1;
            }
            direct *= diag;
        }
    }

    // Matriz singular: det = 0 exacto.
    if (zero_count > 0) {
        res.value = 0.0;
        res.sign = 0;
        return res;
    }

    res.value = direct;   // ya incluye el signo del producto
    res.sign = (negative_count % 2 == 0) ? 1 : -1;
    return res;
}

DeterminantResult calcular_determinante_secuencial(const Matrix& U) {
    return calcular_determinante_omp(U, 1);
}
