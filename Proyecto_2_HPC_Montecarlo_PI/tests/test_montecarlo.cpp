#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include "ran_reentrant.hpp"
#include "montecarlo_pi.hpp"

// Verificacion propia que NO depende de NDEBUG. Con CHECK(), compilar
// con -O3 -DNDEBUG elimina todas las comprobaciones y la suite pasa
// trivialmente aunque un RNG este roto.
#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FALLO en %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

void test_reentrancy_determinism() {
    std::cout << "[TEST 1] Verificacion de reentrancia y determinismo de semillas..." << std::endl;

    Ran2State s1, s2;
    ran2th_init(&s1, 987654321);
    ran2th_init(&s2, 987654321);

    for (int i = 0; i < 1000; ++i) {
        double v1 = ran2th(&s1);
        double v2 = ran2th(&s2);
        CHECK(v1 == v2 && "Fallo determinismo en ran2th para dos estados independientes con misma semilla");
    }

    Ran3State r1, r2;
    ran3th_init(&r1, 987654321);
    ran3th_init(&r2, 987654321);

    for (int i = 0; i < 1000; ++i) {
        double v1 = ran3th(&r1);
        double v2 = ran3th(&r2);
        CHECK(v1 == v2 && "Fallo determinismo en ran3th para dos estados independientes con misma semilla");
    }

    std::cout << "  -> PASO: Estados aislados con misma semilla producen secuencias identicas bit a bit.\n" << std::endl;
}

void test_seed_diversity() {
    std::cout << "[TEST 2] Verificacion de dispersion e independencia entre hilos..." << std::endl;

    Ran2State s1, s2;
    ran2th_init(&s1, 12345);
    ran2th_init(&s2, 12345 + 104729);

    int diff_count = 0;
    for (int i = 0; i < 100; ++i) {
        if (ran2th(&s1) != ran2th(&s2)) {
            diff_count++;
        }
    }
    CHECK(diff_count == 100 && "Semillas distintas produjeron colision de valores en ran2th");

    std::cout << "  -> PASO: Semillas distintas generan secuencias completamente diferenciadas.\n" << std::endl;
}

void test_range_and_statistics() {
    std::cout << "[TEST 3] Verificacion de rango y momentos estadisticos (U(0,1))..." << std::endl;

    const int N = 1000000;
    Ran2State s;
    ran2th_init(&s, 42);

    double sum = 0.0;
    double sum_sq = 0.0;

    for (int i = 0; i < N; ++i) {
        double val = ran2th(&s);
        CHECK(val >= 0.0 && val < 1.0 && "Valor de ran2th fuera del rango [0.0, 1.0)");
        sum += val;
        sum_sq += val * val;
    }

    double mean = sum / N;
    double variance = (sum_sq / N) - (mean * mean);

    // Para U(0,1): media teorica = 0.5, varianza teorica = 1/12 ≈ 0.083333
    CHECK(std::abs(mean - 0.5) < 0.005 && "Media de ran2th fuera de tolerancia");
    CHECK(std::abs(variance - (1.0 / 12.0)) < 0.005 && "Varianza de ran2th fuera de tolerancia");

    std::cout << "  -> PASO: Media = " << mean << " (esp: 0.5), Varianza = " 
              << variance << " (esp: 0.08333)\n" << std::endl;
}

void test_multithread_pi_convergence() {
    std::cout << "[TEST 4] Verificacion de convergencia de Monte Carlo (10^7 muestras)..." << std::endl;

    uint64_t samples = 10000000ULL;
    MonteCarloResult res_ran2 = montecarlo_pi_ran2th(samples, 4);
    MonteCarloResult res_ran3 = montecarlo_pi_ran3th(samples, 4);
    MonteCarloResult res_mt = montecarlo_pi_mt19937(samples, 4);

    CHECK(std::abs(res_ran2.pi_estimate - PI_EXACT) < 0.005 && "Error de estimacion en ran2th excede 0.005");
    CHECK(std::abs(res_ran3.pi_estimate - PI_EXACT) < 0.005 && "Error de estimacion en ran3th excede 0.005");
    CHECK(std::abs(res_mt.pi_estimate - PI_EXACT) < 0.005 && "Error de estimacion en mt19937 excede 0.005");

    std::cout << "  -> PASO:\n"
              << "     ran2th:   pi = " << res_ran2.pi_estimate << " (err = " << res_ran2.absolute_error << ")\n"
              << "     ran3th:   pi = " << res_ran3.pi_estimate << " (err = " << res_ran3.absolute_error << ")\n"
              << "     mt19937:  pi = " << res_mt.pi_estimate << " (err = " << res_mt.absolute_error << ")\n"
              << std::endl;
}

void test_edge_cases() {
    std::cout << "[TEST 5] Verificacion de casos borde (samples=0, hilos=0)..." << std::endl;

    // samples == 0 antes producia division por cero y NaN.
    MonteCarloResult r0 = montecarlo_pi_ran2th(0, 4);
    CHECK(r0.hits == 0 && "samples=0 debe producir 0 aciertos");
    CHECK(r0.pi_estimate == 0.0 && "samples=0 debe producir pi=0 sin NaN");
    CHECK(r0.mpoints_per_sec == 0.0 && "samples=0 debe producir rendimiento=0 sin NaN");

    // num_threads <= 0 antes llegaba a OpenMP con un valor invalido.
    MonteCarloResult r1 = montecarlo_pi_ran2th(1000, 0);
    CHECK(r1.hits == 0 && "hilos=0 debe producir 0 aciertos");
    CHECK(r1.pi_estimate == 0.0 && "hilos=0 debe producir pi=0 sin NaN");

    MonteCarloResult r2 = montecarlo_pi_ran3th(1000, -1);
    CHECK(r2.hits == 0 && "hilos negativos debe producir 0 aciertos");

    MonteCarloResult r3 = montecarlo_pi_mt19937(0, 2);
    CHECK(r3.hits == 0 && "samples=0 en mt19937 debe producir 0 aciertos");

    // ran3th con semilla > MSEED: antes ma[55] quedaba negativo y la
    // tabla de barajado se corrompia. Ahora debe permanecer en [0, 1).
    Ran3State s3;
    ran3th_init(&s3, 200000000L);
    for (int i = 0; i < 10000; ++i) {
        double v = ran3th(&s3);
        CHECK(v >= 0.0 && v < 1.0 && "ran3th con semilla > MSEED fuera de [0,1)");
    }

    std::cout << "  -> PASO: entradas degeneradas se manejan sin NaN ni crash.\n" << std::endl;
}

int main() {
    std::cout << "  SUITE DE PRUEBAS UNITARIAS (PROYECTO 2)\n";

    test_reentrancy_determinism();
    test_seed_diversity();
    test_range_and_statistics();
    test_multithread_pi_convergence();
    test_edge_cases();

    std::cout << "TODAS LAS PRUEBAS UNITARIAS DEL PROYECTO 2 PASARON EXITOSAMENTE.\n";
    return 0;
}
