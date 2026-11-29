#ifndef MATRIX_HPP
#define MATRIX_HPP

#include <vector>
#include <string>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <cmath>
#include <random>

/**
 * @brief Contenedor de matriz densa row-major sobre std::vector<double>.
 *
 * La clase Matrix encapsula una matriz densa de tamaño arbitrario, 
 * almacenada en un vector contiguo en memoria (row-major). 
 * Proporciona acceso seguro a elementos, generación de matrices aleatorias 
 * y operaciones básicas como multiplicación y cálculo de normas.
 */
class Matrix {
public:
    int rows;
    int cols;
    std::vector<double> data;

    Matrix() : rows(0), cols(0) {}
    Matrix(int r, int c, double init_val = 0.0)
        : rows(r), cols(c), data(static_cast<size_t>(r) * c, init_val) {}

    inline double& operator()(int r, int c) { // Acceso contiguo row-major
        return data[static_cast<size_t>(r) * cols + c];
    }

    inline const double& operator()(int r, int c) const { // Acceso contiguo row-major
        return data[static_cast<size_t>(r) * cols + c];
    }

    inline double& at(int r, int c) { // Acceso con chequeo de rango
        if (r < 0 || r >= rows || c < 0 || c >= cols) {
            throw std::out_of_range("Indice de matriz fuera de rango");
        }
        return data[static_cast<size_t>(r) * cols + c];
    }

    inline const double& at(int r, int c) const { // Acceso con chequeo de rango
        if (r < 0 || r >= rows || c < 0 || c >= cols) {
            throw std::out_of_range("Indice de matriz fuera de rango");
        }
        return data[static_cast<size_t>(r) * cols + c];
    }

    static Matrix zeros(int r, int c) { // Matriz r x c inicializada a 0.0
        return Matrix(r, c, 0.0);
    }

    static Matrix identity(int n) { // Matriz identidad n x n
        Matrix I(n, n, 0.0);
        for (int i = 0; i < n; ++i) {
            I(i, i) = 1.0;
        }
        return I;
    }

    /**
     * @brief Genera matriz cuadrada aleatoria uniforme en [min_val, max_val).
     *
     * La semilla permite reproducibilidad. Si `strictly_dominant` es true, 
     * fuerza que la matriz generada sea estrictamente diagonalmente dominante,
     * lo que garantiza que la factorización LU sin pivoteo sea estable.
     *
     * @param[in] n                 Dimension (n x n).
     * @param[in] min_val           Limite inferior del rango.
     * @param[in] max_val           Limite superior del rango.
     * @param[in] seed              Semilla de mt19937_64 (reproducibilidad).
     * @param[in] strictly_dominant Si true, fuerza dominancia diagonal estricta.
     * @return Matriz n x n.
     */
    static Matrix random(int n, double min_val = -10.0, double max_val = 10.0,
                         unsigned int seed = 42, bool strictly_dominant = true);

    /**
     * @brief Producto C = A * B paralelizado con OpenMP.
     *
     * Transpone B internamente para que el bucle interno `k` acceda de
     * forma contigua a A(i,k) y Bt(j,k), evitando fallos de cache.
     *
     * @param[in] A           Matriz m x k.
     * @param[in] B           Matriz k x n.
     * @param[in] num_threads Hilos OpenMP.
     * @return C = A*B (m x n).
     * @throws std::invalid_argument si A.cols != B.rows.
     */
    static Matrix multiplicar(const Matrix& A, const Matrix& B, int num_threads = 1);

    /**
     * @brief Norma de Frobenius de la diferencia: ||A - B||_F.
     * @throws std::invalid_argument si las dimensiones no coinciden.
     */
    static double frobenius_norm_diff(const Matrix& A, const Matrix& B);

    /**
     * @brief Imprime una vista truncada de la matriz.
     *
     * @param[in] name     Etiqueta opcional.
     * @param[in] max_rows Filas maximas a mostrar.
     * @param[in] max_cols Columnas maximas a mostrar.
     */
    void print(const std::string& name = "", int max_rows = 10, int max_cols = 10) const;
};

#endif // MATRIX_HPP
