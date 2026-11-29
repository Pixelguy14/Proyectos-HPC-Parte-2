#ifndef LU_WAVEFRONT_HPP
#define LU_WAVEFRONT_HPP

#include "matrix.hpp"

// Factorizacion Doolittle secuencial para referencia y calculo de Speedup
bool lu_doolittle_secuencial(const Matrix& A, Matrix& L, Matrix& U);

// Factorizacion Doolittle paralela mediante Wavefront / Anti-diagonales (2n - 1 pasos)
// Utiliza barreras de sincronizacion entre pasos y divide las celdas de cada ola entre hilos
bool lu_doolittle_wavefront_omp(const Matrix& A, Matrix& L, Matrix& U, int num_threads = 4);

#endif // LU_WAVEFRONT_HPP
