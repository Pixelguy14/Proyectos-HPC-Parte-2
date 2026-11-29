#include "ran_reentrant.hpp"
#include <cmath>

/* Implementación de los generadores de números aleatorios reentrantes ran2th y ran3th
 * basados en las versiones de Numerical Recipes. Se han adaptado para ser reentrantes
 * y permitir múltiples hilos de ejecución sin interferencias entre ellos.
 */
void ran2th_init(Ran2State* s, long seed) {
    // Si la semilla es positiva, se convierte a negativa para forzar la inicializacion de la tabla iv
    if (seed > 0) {
        s->idum = -seed;
    } else if (seed == 0) {
        s->idum = -1;
    } else {
        s->idum = seed;
    }

    s->idum2 = 123456789;
    s->iy = 0;
    for (int j = 0; j < NTAB; ++j) {
        s->iv[j] = 0;
    }

    // Fase de inicializacion y barajado de la tabla iv
    if (s->idum <= 0) {
        if (-(s->idum) < 1) s->idum = 1;
        else s->idum = -(s->idum);
        s->idum2 = s->idum;

        for (int j = NTAB + 7; j >= 0; j--) {
            long k = s->idum / IQ1;
            s->idum = IA1 * (s->idum - k * IQ1) - k * IR1;
            if (s->idum < 0) s->idum += IM1;
            if (j < NTAB) s->iv[j] = s->idum;
        }
        s->iy = s->iv[0];
    }
}

/**
 * @brief Genera un número aleatorio uniforme en el rango (0,1) usando el generador ran2th.
 * 
 * @param s Puntero al estado del generador.
 * @return double Número aleatorio uniforme en (0,1).
 */
double ran2th(Ran2State* s) {
    long k = s->idum / IQ1;
    s->idum = IA1 * (s->idum - k * IQ1) - k * IR1;
    if (s->idum < 0) s->idum += IM1;

    k = s->idum2 / IQ2;
    s->idum2 = IA2 * (s->idum2 - k * IQ2) - k * IR2;
    if (s->idum2 < 0) s->idum2 += IM2;

    int j = static_cast<int>(s->iy / NDIV);
    s->iy = s->iv[j] - s->idum2;
    s->iv[j] = s->idum;
    if (s->iy < 1) s->iy += IMM1;

    double temp = AM * s->iy;
    if (temp > RNMX) return RNMX;
    return temp;
}

/**
 * @brief Inicializa el estado del generador ran3th.
 * 
 * @param s Puntero al estado del generador.
 * @param seed Semilla para la inicialización.
 */
void ran3th_init(Ran3State* s, long seed) {
    // El Apendice 2 muestra mj = MSEED - |seed| sin labs() exterior;
    // para seed > MSEED eso produce mj < 0 y corrompe la tabla de
    // barajado. Aplicamos la correccion mj = |MSEED - |seed||, presente
    // en ediciones posteriores de Numerical Recipes. Para seed < MSEED
    // (todas las usadas en el reporte) la secuencia es bit-identica al
    // original, porque MSEED - |seed| > 0.
    const long s_abs = (seed < 0) ? -seed : seed;
    long mj = MSEED - s_abs;
    if (mj < 0) mj = -mj;
    mj %= MBIG;
    s->ma[55] = mj;
    long mk = 1;

    for (int i = 1; i <= 54; i++) {
        int ii = (21 * i) % 55;
        s->ma[ii] = mk;
        mk = mj - mk;
        if (mk < MZ) mk += MBIG;
        mj = s->ma[ii];
    }

    for (int k = 1; k <= 4; k++) {
        for (int i = 1; i <= 55; i++) {
            s->ma[i] -= s->ma[1 + (i + 30) % 55];
            if (s->ma[i] < MZ) s->ma[i] += MBIG;
        }
    }

    s->inext = 0;
    s->inextp = 31;
}

/**
 * @brief Genera un número aleatorio uniforme en el rango (0,1) usando el generador ran3th.
 * 
 * @param s Puntero al estado del generador.
 * @return double Número aleatorio uniforme en (0,1).
 */
double ran3th(Ran3State* s) {
    if (++(s->inext) == 56) s->inext = 1;
    if (++(s->inextp) == 56) s->inextp = 1;

    long mj = s->ma[s->inext] - s->ma[s->inextp];
    if (mj < MZ) mj += MBIG;
    s->ma[s->inext] = mj;

    return mj * FAC;
}
