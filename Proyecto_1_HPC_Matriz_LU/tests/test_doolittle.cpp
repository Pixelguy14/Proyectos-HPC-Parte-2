#include <iostream>
#include <cassert>
#include <cmath>
#include "matrix.hpp"
#include "lu_wavefront.hpp"
#include "determinant.hpp"
#include "linear_solver.hpp"

/**
 * @file test_doolittle.cpp
 * @brief Tests unitarios del nucleo del proyecto:
 *        factorizacion LU, determinante e inversion sobre matrices
 *        pequenias con solucion conocida y caso singular.
 */

/**
 * @brief Verifica el ejemplo 4x4 de la clase: L, U, det=210, AX=I.
 */
void test_class_example_4x4() {
    std::cout << "[TEST 1] Verificacion del caso de clase 4x4..." << std::endl;
    Matrix A(4, 4);
    A(0, 0) =  2.0; A(0, 1) = 1.0; A(0, 2) = -1.0; A(0, 3) =  3.0;
    A(1, 0) =  4.0; A(1, 1) = 5.0; A(1, 2) =  0.0; A(1, 3) =  7.0;
    A(2, 0) = -2.0; A(2, 1) = 2.0; A(2, 2) =  8.0; A(2, 3) =  0.0;
    A(3, 0) =  6.0; A(3, 1) = 9.0; A(3, 2) =  1.0; A(3, 3) = 18.0;

    Matrix L, U;
    bool ok = lu_doolittle_wavefront_omp(A, L, U, 4);
    assert(ok && "La descomposicion LU fallo para matriz 4x4");

    // Valores esperados de L
    assert(std::abs(L(0, 0) - 1.0) < 1e-12);
    assert(std::abs(L(1, 0) - 2.0) < 1e-12);
    assert(std::abs(L(2, 0) - (-1.0)) < 1e-12);
    assert(std::abs(L(3, 0) - 3.0) < 1e-12);
    assert(std::abs(L(2, 1) - 1.0) < 1e-12);
    assert(std::abs(L(3, 1) - 2.0) < 1e-12);
    assert(std::abs(L(3, 2) - 0.0) < 1e-12);

    // Valores esperados de U
    assert(std::abs(U(0, 0) - 2.0) < 1e-12);
    assert(std::abs(U(1, 1) - 3.0) < 1e-12);
    assert(std::abs(U(2, 2) - 5.0) < 1e-12);
    assert(std::abs(U(3, 3) - 7.0) < 1e-12);

    // Reconstruccion ||A - L*U||
    Matrix LU = Matrix::multiplicar(L, U, 4);
    double err_lu = Matrix::frobenius_norm_diff(A, LU);
    assert(err_lu < 1e-12 && "Error de reconstruccion ||A - LU|| excede tolerancia");

    // Determinante esperado: 2 * 3 * 5 * 7 = 210
    DeterminantResult det_res = calcular_determinante_omp(U, 4);
    assert(std::abs(det_res.value - 210.0) < 1e-10 && "Determinante incorrecto");
    assert(det_res.sign == 1 && "Signo de determinante incorrecto");

    // Inversion
    Matrix Y, X;
    bool inv_ok = invertir_matriz_lu(L, U, Y, X, 4);
    assert(inv_ok && "Inversion fallo");

    Matrix I = Matrix::identity(4);
    Matrix LY = Matrix::multiplicar(L, Y, 4);
    double err_ly = Matrix::frobenius_norm_diff(LY, I);
    assert(err_ly < 1e-12 && "Error en LY = I excede tolerancia");

    Matrix AX = Matrix::multiplicar(A, X, 4);
    double err_inv = Matrix::frobenius_norm_diff(AX, I);
    assert(err_inv < 1e-12 && "Error en AX = I excede tolerancia");

    std::cout << "  -> PASO: det(A) = " << det_res.value
              << ", ||A - LU|| = " << err_lu
              << ", ||AX - I|| = " << err_inv << "\n\n";
}

/**
 * @brief Verifica el pipeline sobre la identidad: L=I, U=I, det=1, inv(I)=I.
 */
void test_identity() {
    std::cout << "[TEST 2] Verificacion de matriz Identidad 16x16..." << std::endl;
    int n = 16;
    Matrix I = Matrix::identity(n);
    Matrix L, U, Y, X;
    bool ok = lu_doolittle_wavefront_omp(I, L, U, 4);
    assert(ok);

    DeterminantResult det = calcular_determinante_omp(U, 4);
    assert(std::abs(det.value - 1.0) < 1e-12);
    assert(det.sign == 1);

    invertir_matriz_lu(L, U, Y, X, 4);
    double err_inv = Matrix::frobenius_norm_diff(X, I);
    assert(err_inv < 1e-14);

    std::cout << "  -> PASO: det(I) = " << det.value
              << ", ||inv(I) - I|| = " << err_inv << "\n\n";
}

/**
 * @brief Verifica que el pipeline detecta una matriz singular.
 *
 * Usa el 4x4 de clase con la fila 1 duplicada de la fila 0. El pivote
 * U(1,1) resulta exactamente 0, por lo que la deteccion no depende de
 * cancelacion flotante.
 */
void test_singular() {
    std::cout << "[TEST 3] Verificacion de deteccion de matriz singular..." << std::endl;
    Matrix A(4, 4);
    A(0, 0) =  2.0; A(0, 1) = 1.0; A(0, 2) = -1.0; A(0, 3) =  3.0;
    A(1, 0) =  2.0; A(1, 1) = 1.0; A(1, 2) = -1.0; A(1, 3) =  3.0;
    A(2, 0) = -2.0; A(2, 1) = 2.0; A(2, 2) =  8.0; A(2, 3) =  0.0;
    A(3, 0) =  6.0; A(3, 1) = 9.0; A(3, 2) =  1.0; A(3, 3) = 18.0;

    Matrix L, U;
    bool ok = lu_doolittle_wavefront_omp(A, L, U, 4);
    assert(!ok && "Debe detectar la matriz como singular");

    Matrix Y, X;
    bool inv_ok = invertir_matriz_lu(L, U, Y, X, 4);
    assert(!inv_ok && "La inversion de matriz singular debe fallar");

    std::cout << "  -> PASO: singularidad detectada correctamente\n\n";
}

int main() {
    std::cout << "  TESTS NUCLEO (PROYECTO 1 - LU OMP)\n";

    test_class_example_4x4();
    test_identity();
    test_singular();

    std::cout << "TODOS LOS TESTS NUCLEO PASARON EXITOSAMENTE.\n";
    return 0;
}
