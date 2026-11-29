#ifndef LINEAR_SOLVER_HPP
#define LINEAR_SOLVER_HPP

#include "matrix.hpp"

// Resuelve LY = I mediante sustitucion hacia adelante (Forward Substitution)
// Paralelizado por columnas j in [0, n-1] con OpenMP
bool sustitucion_hacia_adelante_omp(const Matrix& L, Matrix& Y, int num_threads = 4);

// Resuelve UX = Y mediante sustitucion hacia atras (Backward Substitution)
// Paralelizado por columnas j in [0, n-1] de abajo hacia arriba con OpenMP
bool sustitucion_hacia_atras_omp(const Matrix& U, const Matrix& Y, Matrix& X, int num_threads = 4);

// Realiza la inversion completa de matriz A a partir de L y U: A^-1 = X
bool invertir_matriz_lu(const Matrix& L, const Matrix& U, Matrix& Y, Matrix& X, int num_threads = 4);

#endif // LINEAR_SOLVER_HPP
