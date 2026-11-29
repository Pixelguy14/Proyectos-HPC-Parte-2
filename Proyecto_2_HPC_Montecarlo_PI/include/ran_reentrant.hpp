#ifndef RAN_REENTRANT_HPP
#define RAN_REENTRANT_HPP

#include <cstdint>

// Constantes de Numerical Recipes in C para ran2
constexpr long IM1 = 2147483563;
constexpr long IM2 = 2147483399;
constexpr double AM = (1.0 / IM1);
constexpr long IMM1 = (IM1 - 1);
constexpr long IA1 = 40014;
constexpr long IA2 = 40692;
constexpr long IQ1 = 53668;
constexpr long IQ2 = 52774;
constexpr long IR1 = 12211;
constexpr long IR2 = 3791;
constexpr int NTAB = 32;
constexpr long NDIV = (1 + IMM1 / NTAB);
constexpr double EPS = 1.2e-7;
constexpr double RNMX = (1.0 - EPS);

// Estructura de estado para hacer ran2 completamente reentrante (thread-safe)
struct Ran2State {
    long idum;
    long idum2;
    long iy;
    long iv[NTAB];
};

void ran2th_init(Ran2State* state, long seed);

// NOTA (limitacion heredada de Numerical Recipes):
//   ran2th_init(s, 0) y ran2th_init(s, 1) producen la MISMA secuencia,
//   y ran2th_init(s, k) y ran2th_init(s, -k) tambien coinciden.
//   Es parte del algoritmo original de ran2, no de esta implementacion.
//   Para evitar flujos duplicados se recomienda usar semillas positivas
//   distintas, por ejemplo base_seed + tid * 104729.
double ran2th(Ran2State* state);


// Constantes de Numerical Recipes in C para ran3 (Metodo substractivo de Knuth)
constexpr long MBIG = 1000000000;
constexpr long MSEED = 161803398;
constexpr long MZ = 0;
constexpr double FAC = (1.0 / MBIG);

// Estructura de estado para hacer ran3 completamente reentrante
struct Ran3State {
    int inext;
    int inextp;
    long ma[56];
};

void ran3th_init(Ran3State* state, long seed);
double ran3th(Ran3State* state);

#endif // RAN_REENTRANT_HPP
