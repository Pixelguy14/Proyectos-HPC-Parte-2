#include <iostream>
#include <cassert>
#include <cmath>
#include "matrix.hpp"

/**
 * @file test_extra.cpp
 * @brief Tests de utilidades de Matrix (multiplicar, frobenius, random).
 *
 * Estos tests NO forman parte del alcance evaluado del proyecto; se
 * incluyen como verificacion de las funciones de soporte usadas para
 * validar el pipeline LU.
 */

/**
 * @brief Producto 2x2 con resultado entero conocido.
 */
void test_multiplicar_2x2() {
    std::cout << "[EXTRA 1] Matrix::multiplicar (2x2 conocido)..." << std::endl;
    Matrix A(2, 2);
    A(0, 0) = 1; A(0, 1) = 2; A(1, 0) = 3; A(1, 1) = 4;
    Matrix B(2, 2);
    B(0, 0) = 5; B(0, 1) = 6; B(1, 0) = 7; B(1, 1) = 8;

    Matrix C = Matrix::multiplicar(A, B, 1);
    // [1 2] * [5 6] = [19 22]
    // [3 4]   [7 8]   [43 50]
    assert(std::abs(C(0, 0) - 19.0) < 1e-12);
    assert(std::abs(C(0, 1) - 22.0) < 1e-12);
    assert(std::abs(C(1, 0) - 43.0) < 1e-12);
    assert(std::abs(C(1, 1) - 50.0) < 1e-12);
    std::cout << "  -> PASO\n\n";
}

/**
 * @brief Norma de Frobenius sobre diferencia conocida.
 */
void test_frobenius_norm() {
    std::cout << "[EXTRA 2] Matrix::frobenius_norm_diff..." << std::endl;
    Matrix A(2, 2);
    A(0, 0) = 1; A(0, 1) = 2; A(1, 0) = 3; A(1, 1) = 4;
    Matrix B(2, 2);
    B(0, 0) = 0; B(0, 1) = 2; B(1, 0) = 3; B(1, 1) = 6;
    // diff = [1 0; 0 -2], ||diff||_F = sqrt(1 + 4) = sqrt(5)
    double n = Matrix::frobenius_norm_diff(A, B);
    assert(std::abs(n - std::sqrt(5.0)) < 1e-12);
    std::cout << "  -> PASO\n\n";
}

/**
 * @brief Misma semilla -> misma matriz (reproducibilidad).
 */
void test_random_determinism() {
    std::cout << "[EXTRA 3] Matrix::random reproducibilidad por semilla..." << std::endl;
    Matrix A = Matrix::random(8, -10.0, 10.0, 42, true);
    Matrix B = Matrix::random(8, -10.0, 10.0, 42, true);
    double diff = Matrix::frobenius_norm_diff(A, B);
    assert(diff == 0.0 && "Misma semilla debe producir misma matriz");
    std::cout << "  -> PASO\n\n";
}

/**
 * @brief strictly_dominant == true garantiza dominancia diagonal estricta.
 */
void test_random_dominant() {
    std::cout << "[EXTRA 4] Matrix::random dominancia estricta..." << std::endl;
    Matrix A = Matrix::random(16, -10.0, 10.0, 7, true);
    for (int i = 0; i < A.rows; ++i) {
        double row_sum = 0.0;
        for (int j = 0; j < A.cols; ++j) {
            if (i != j) row_sum += std::abs(A(i, j));
        }
        assert(std::abs(A(i, i)) > row_sum && "Dominancia estricta violada");
    }
    std::cout << "  -> PASO\n\n";
}

int main() {
    std::cout << "TESTS EXTRA (UTILIDADES)\n";

    test_multiplicar_2x2();
    test_frobenius_norm();
    test_random_determinism();
    test_random_dominant();

    std::cout << "TODOS LOS TESTS EXTRA PASARON EXITOSAMENTE.\n";
    return 0;
}
