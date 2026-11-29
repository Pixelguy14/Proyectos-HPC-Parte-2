#include "lu_wavefront.hpp"
#include <algorithm>
#include <cmath>
#include <omp.h>
#include <iostream>

/**
 * @file lu_wavefront.cpp
 * @brief Implementacion de la factorizacion LU de Doolittle secuencial y
 *        por descomposicion "wavefront" (olas diagonales) con OpenMP.
 *
 * @note Ninguno de los dos metodos aplica pivote parcial. La matriz de
 *       entrada A debe ser no singular; para estabilidad numerica se
 *       recomienda que sea diagonalmente dominante.
 */

/**
 * @brief Factorizacion LU de Doolittle secuencial (sin pivote).
 *
 * Descompone A en L (triangular inferior con diagonal unitaria) y U
 * (triangular superior) tales que A = L * U. El recorrido es el clasico
 * de Doolittle: para cada i, primero se calcula la fila i de U y luego
 * la columna i de L, reutilizando los elementos ya calculados.
 *
 * @param[in]  A  Matriz cuadrada de entrada (n x n).
 * @param[out] L  Matriz L resultante (n x n), con L(i,i) = 1.
 * @param[out] U  Matriz U resultante (n x n), triangular superior.
 *
 * @return true si la factorizacion termina con todos los pivotes no
 *         nulos; false si A es singular (|U(i,i)| < 1e-15).
 *
 * @throws std::invalid_argument si A no es cuadrada.
 */
bool lu_doolittle_secuencial(const Matrix& A, Matrix& L, Matrix& U) {
    if (A.rows != A.cols) {
        throw std::invalid_argument("La matriz A debe ser cuadrada para descomposicion LU");
    }
    int n = A.rows;
    L = Matrix::zeros(n, n);
    U = Matrix::zeros(n, n);

    // Diagonal de L con 1s
    for (int i = 0; i < n; ++i) {
        L(i, i) = 1.0;
    }

    for (int i = 0; i < n; ++i) {
        // Fila i de U
        for (int j = i; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < i; ++k) {
                sum += L(i, k) * U(k, j); // Suma de productos de la fila i de L y columna j de U
            }
            U(i, j) = A(i, j) - sum; // Resta de la suma a A(i,j)
        }

        // Verificar pivote
        if (std::abs(U(i, i)) < 1e-15) {
            return false; // Pivote nulo o singular
        }

        // Columna i de L
        for (int j = i + 1; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < i; ++k) {
                sum += L(j, k) * U(k, i); // Suma de productos de la fila j de L y columna i de U
            }
            L(j, i) = (A(j, i) - sum) / U(i, i); // Division por el pivote U(i,i)
        }
    }
    return true;
}

/**
 * @brief Factorizacion LU de Doolittle por descomposicion "wavefront" con OpenMP.
 *
 * El algoritmo procesa la matriz por olas diagonales: la ola `s` agrupa
 * todas las celdas (i, j) con i + j == s. Como cada celda de la ola `s`
 * solo depende de celdas de olas estrictamente anteriores, las celdas de
 * una misma ola son mutuamente independientes y se pueden calcular en
 * paralelo. Hay un total de `2n - 1` olas.
 *
 * Estrategia de paralelizacion:
 *   - Se abre una unica region `#pragma omp parallel`.
 *   - Dentro de ella, todos los hilos recorren el bucle secuencial de
 *     olas `s = 0 .. 2n-2`.
 *   - En cada ola se usa `#pragma omp for` para repartir sus celdas
 *     entre los hilos; la barrera implicita al final del `omp for`
 *     garantiza que la ola `s` este completamente escrita antes de
 *     empezar la ola `s + 1`.
 *
 * @note NO aplica pivote parcial: se asume que A es no singular y,
 *       preferiblemente, diagonalmente dominante. Para matrices
 *       generales use una variante con pivote.
 *
 * @note Para `n` pequenio el overhead de `omp for` en las olas de
 *       longitud 1 puede dominar; si fuera un problema, se podria
 *       ejecutar serialmente las olas con menos de un umbral de celdas.
 *
 * @param[in]  A            Matriz cuadrada de entrada (n x n).
 * @param[out] L            Matriz L (n x n), triangular inferior con 1s en la diagonal.
 * @param[out] U            Matriz U (n x n), triangular superior.
 * @param[in]  num_threads  Numero de hilos OpenMP a utilizar (>= 1).
 *
 * @return true si la factorizacion termina sin detectar pivotes nulos;
 *         false si A se detecta como singular.
 *
 * @throws std::invalid_argument si A no es cuadrada.
 */
bool lu_doolittle_wavefront_omp(const Matrix& A, Matrix& L, Matrix& U, int num_threads) {
    if (A.rows != A.cols) {
        throw std::invalid_argument("La matriz A debe ser cuadrada para descomposicion LU");
    }
    int n = A.rows;
    L = Matrix::zeros(n, n);
    U = Matrix::zeros(n, n);

    // Inicializar diagonal de L con 1s
    for (int i = 0; i < n; ++i) {
        L(i, i) = 1.0;
    }

    bool singular = false;
    int total_steps = 2 * n - 1;

    #pragma omp parallel num_threads(num_threads) shared(A, L, U, singular)
    {
        for (int s = 0; s < total_steps; ++s) {
            // [CORREGIDO] No se salta la ola con `continue`: todos los hilos
            // deben entrar siempre al `#pragma omp for` para participar en su
            // barrera implicita. Si `singular` ya es true, el calculo continua
            // pero las divisiones por pivotes nulos se evitan; el resultado se
            // descarta porque la funcion retorna false.
            int i_min = std::max(0, s - n + 1);
            int i_max = std::min(n - 1, s);

            // [CORREGIDO] schedule(dynamic, 1) en lugar de schedule(static).
            // Dos razones:
            //   1) Las olas tienen longitudes muy variables (1, 2, ..., n, ..., 2, 1).
            //   2) Dentro de una ola, el trabajo por celda tambien varia:
            //      el bucle interno tiene i iteraciones para U y j para L,
            //      con i + j = s. Con `static` los hilos reciben bloques fijos
            //      y se desbalancean; `dynamic` balancea mejor.
            // Alternativa: `schedule(guided)` (menos overhead de scheduling).
            #pragma omp for schedule(dynamic, 1)
            for (int i = i_min; i <= i_max; ++i) {
                int j = s - i;

                if (i <= j) {
                    // Elemento de la matriz U (triangular superior)
                    double sum = 0.0;
                    for (int k = 0; k < i; ++k) {
                        sum += L(i, k) * U(k, j);
                    }
                    U(i, j) = A(i, j) - sum;

                    // Si estamos en la diagonal, verificar no-singularidad
                    if (i == j && std::abs(U(i, i)) < 1e-15) {
                        #pragma omp atomic write // escritura atomica de la variable singular
                        singular = true;
                    }
                } else {
                    // Elemento de la matriz L (triangular inferior)
                    double sum = 0.0;
                    for (int k = 0; k < j; ++k) {
                        sum += L(i, k) * U(k, j);
                    }
                    double pivot = U(j, j);
                    if (std::abs(pivot) > 1e-15) {
                        L(i, j) = (A(i, j) - sum) / pivot;
                    } else {
                        #pragma omp atomic write // escritura atomica de la variable singular
                        singular = true;
                    }
                }
            }
            // Barrera implicita al final de #pragma omp for asegura que todos
            // los elementos de la ola s estan completamente escritos antes de
            // que inicie la ola s + 1.
        }
    }

    return !singular;
}