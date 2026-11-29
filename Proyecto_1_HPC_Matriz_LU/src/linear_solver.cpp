#include "linear_solver.hpp"
#include <cmath>
#include <omp.h>
#include <iostream>

/**
 * @file linear_solver.cpp
 * @brief Resolucion de los sistemas triangulares L*Y = I y U*X = Y para
 *        invertir una matriz a partir de su factorizacion LU.
 *
 * Dado que las columnas de Y (y de X) son independientes entre si, la
 * paralelizacion natural es sobre el indice de columna j. Cada hilo
 * resuelve una o mas columnas de forma completamente independiente,
 * sin sincronizacion dentro del bucle de filas (la dependencia
 * Y(i,j) <- Y(k,j) para k < i es estrictamente secuencial dentro de
 * una misma columna, pero no cruza columnas).
 */

/**
 * @brief Resuelve L * Y = I mediante sustitucion hacia adelante
 *        (forward substitution), paralelizada por columnas.
 *
 * Para cada columna j de Y (que corresponde a resolver L * y_j = e_j,
 * la j-esima columna de la identidad), se calcula y_j(i) de i = 0 a
 * n-1 usando los valores ya calculados y_j(0..i-1) de la misma columna:
 *
 *   y_j(i) = ( e_j(i) - sum_{k<i} L(i,k) * y_j(k) ) / L(i,i)
 *
 * Las columnas son independientes entre si, de ahi la paralelizacion
 * con `#pragma omp parallel for` sobre j.
 *
 * @param[in]  L            Matriz cuadrada n x n (tipicamente triangular
 *                          inferior). Para Doolittle, L(i,i) = 1.0.
 * @param[out] Y            Matriz n x n resultado (columnas de la inversa
 *                          de L: Y = L^{-1} * I).
 * @param[in]  num_threads  Numero de hilos OpenMP a usar.
 *
 * @return true si todos los pivotes L(i,i) son no nulos; false si se
 *         detecta alguno con magnitud < 1e-15 (L singular).
 *
 * @throws std::invalid_argument si L no es cuadrada.
 *
 * @note [CORREGIDO] La version original dividia solo en la parte
 *       `Y(i,j) = sum` sin dividir por L(i,i), asumiendo L unitaria
 *       inferior (Doolittle). Se anade la division por L(i,i) para
 *       soportar L triangular general. Para Doolittle L(i,i) = 1.0
 *       exacto en coma flotante, por lo que `sum / 1.0 == sum` bit a
 *       bit y no hay cambio numerico respecto a la version original.
 *
 * @note El trabajo por columna es uniforme (n(n-1)/2 operaciones por
 *       columna), por lo que `schedule(static)` es optimo. No hay
 *       desbalance de carga.
 */
bool sustitucion_hacia_adelante_omp(const Matrix& L, Matrix& Y, int num_threads) {
    if (L.rows != L.cols) {
        throw std::invalid_argument("L debe ser cuadrada");
    }
    const int n = L.rows;
    Y = Matrix::zeros(n, n);

    bool singular = false;

    // Paralelizacion independiente por columnas j in [0, n-1]
    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (int j = 0; j < n; ++j) {
        // [CORREGIDO] Lectura atomica del flag compartido. La version
        // original hacia `if (singular) continue;` con lectura no atomica
        // mientras que la escritura ya era `atomic write` -> UB formal
        // segun OpenMP 5.x (las lecturas concurrentes de una variable
        // escrita con atomic deben ser atomicas o estar separadas por
        // un flush/barrier).
        bool stop = false;
        #pragma omp atomic read
        stop = singular;
        if (stop) continue;

        for (int i = 0; i < n; ++i) {
            double sum = (i == j) ? 1.0 : 0.0; // Columna j de la identidad
            for (int k = 0; k < i; ++k) {
                sum -= L(i, k) * Y(k, j);
            }

            // [NUEVO] Verificacion de pivote + division por L(i,i).
            // Para Doolittle L(i,i) == 1.0 exacto, division exacta.
            const double pivot = L(i, i);
            if (std::abs(pivot) < 1e-15) {
                #pragma omp atomic write
                singular = true;
                break;
            }
            Y(i, j) = sum / pivot; // Division por pivote (L(i,i) != 1.0 en general)
        }
    }
    return !singular;
}

/**
 * @brief Resuelve U * X = Y mediante sustitucion hacia atras
 *        (backward substitution), paralelizada por columnas.
 *
 * Para cada columna j de X (que corresponde a resolver U * x_j = y_j,
 * la j-esima columna de Y), se calcula x_j(i) de i = n-1 a 0 usando
 * los valores ya calculados x_j(i+1..n-1) de la misma columna:
 *
 *   x_j(i) = ( y_j(i) - sum_{k>i} U(i,k) * x_j(k) ) / U(i,i)
 *
 * Las columnas son independientes entre si, de ahi la paralelizacion
 * sobre j. A diferencia de forward, aqui SI hay division por U(i,i)
 * porque U no es unitaria en general (esa es la razon por la que se
 * verifica el pivote).
 *
 * @param[in]  U            Matriz cuadrada n x n triangular superior.
 * @param[in]  Y            Matriz n x n con los terminos independientes
 *                          (resultado de forward substitution).
 * @param[out] X            Matriz n x n resultado (X = U^{-1} * Y).
 * @param[in]  num_threads  Numero de hilos OpenMP a usar.
 *
 * @return true si todos los pivotes U(i,i) son no nulos; false si se
 *         detecta alguno con magnitud < 1e-15 (U singular).
 *
 * @throws std::invalid_argument si las dimensiones de U e Y son
 *         incompatibles o U no es cuadrada.
 *
 * @note El `break` del bucle interno `i` es seguro: NO sale del
 *       `#pragma omp for`, solo abandona la columna actual cuando se
 *       detecta un pivote nulo. La barrera implicita al final del
 *       `omp for` sigue siendo ejecutada por todos los hilos.
 *
 * @note Igual que en forward, el trabajo por columna es uniforme
 *       (n(n-1)/2 operaciones por columna) -> `schedule(static)` optimo.
 */
bool sustitucion_hacia_atras_omp(const Matrix& U, const Matrix& Y, Matrix& X, int num_threads) {
    if (U.rows != U.cols || U.rows != Y.rows || U.cols != Y.cols) {
        throw std::invalid_argument("Dimensiones incompatibles para sustitucion hacia atras");
    }
    const int n = U.rows;
    X = Matrix::zeros(n, n);

    bool singular = false;

    // Paralelizacion independiente por columnas j in [0, n-1].
    // [CORREGIDO] `shared(singular)` eliminado: era redundante porque
    // `singular` es una variable del scope externo, y por defecto toda
    // variable declarada fuera de la region `omp parallel` es shared.
    // El `shared()` explicito aqui solo generaba ruido y sugeria que
    // el autor dudaba del default.
    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (int j = 0; j < n; ++j) {
        // [CORREGIDO] Lectura atomica del flag. En esta funcion era MAS
        // critico que en lu_wavefront: aqui no hay `#pragma omp for`
        // entre iteraciones del bucle de filas, por lo que NO hay
        // barrier implicito que haga flush de `singular` al resto de
        // los hilos. Sin atomic read, un hilo podria seguir trabajando
        // con pivotes invalidos mientras otro ya detecto la singularidad.
        bool stop = false;
        #pragma omp atomic read
        stop = singular;
        if (stop) continue;

        for (int i = n - 1; i >= 0; --i) {
            double sum = Y(i, j);
            for (int k = i + 1; k < n; ++k) {
                sum -= U(i, k) * X(k, j);
            }
            const double pivot = U(i, i);
            if (std::abs(pivot) < 1e-15) {
                #pragma omp atomic write
                singular = true;
                break;
            }
            X(i, j) = sum / pivot;
        }
    }
    return !singular;
}

/**
 * @brief Invierte una matriz A a partir de su factorizacion A = L * U.
 *
 * Resuelve en dos etapas:
 *   1. Forward:  L * Y = I   (Y = L^{-1})
 *   2. Backward: U * X = Y   (X = U^{-1} * Y = A^{-1})
 *
 * @param[in]  L            Factor L (triangular inferior, diagonal 1s).
 * @param[in]  U            Factor U (triangular superior).
 * @param[out] Y            Solucion intermedia L * Y = I.
 * @param[out] X            Inversa de A: A * X = I.
 * @param[in]  num_threads  Numero de hilos OpenMP a usar.
 *
 * @return true si ambas etapas terminan sin detectar singularidad;
 *         false en caso contrario.
 *
 * @throws std::invalid_argument si L y U no tienen dimensiones
 *         compatibles entre si (ambas n x n con el mismo n).
 *
 * @note [NUEVO] La version original delegaba toda la validacion a las
 *       funciones internas pero no verificaba que L y U tuvieran el
 *       MISMO tamano. Ahora se valida antes de entrar a forward.
 */
bool invertir_matriz_lu(const Matrix& L, const Matrix& U, Matrix& Y, Matrix& X, int num_threads) {
    // [NUEVO] Validacion cruzada de dimensiones L / U.
    if (L.rows != L.cols || U.rows != U.cols || L.rows != U.rows) {
        throw std::invalid_argument(
            "Dimensiones incompatibles en invertir_matriz_lu: "
            "L y U deben ser cuadradas del mismo tamano");
    }
    if (!sustitucion_hacia_adelante_omp(L, Y, num_threads)) {
        return false;
    }
    return sustitucion_hacia_atras_omp(U, Y, X, num_threads);
}