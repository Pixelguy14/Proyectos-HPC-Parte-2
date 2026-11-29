#ifndef MONTECARLO_PI_HPP
#define MONTECARLO_PI_HPP

#include <cstdint>
#include <string>

// Metodo analitico exacto de referencia
constexpr double PI_EXACT = 3.14159265358979323846;

struct MonteCarloResult {
    uint64_t total_samples;
    uint64_t hits;
    double pi_estimate;
    double absolute_error;
    double relative_error_pct;
    double elapsed_seconds;
    double mpoints_per_sec; // Millones de puntos evaluados por segundo
    int num_threads;
    std::string rng_name;

    void print() const;
};

// Simulacion de Monte Carlo con ran2th (L'Ecuyer reentrante)
MonteCarloResult montecarlo_pi_ran2th(uint64_t samples, int num_threads = 1, long base_seed = 123456789);

// Simulacion de Monte Carlo con ran3th (Knuth reentrante)
MonteCarloResult montecarlo_pi_ran3th(uint64_t samples, int num_threads = 1, long base_seed = 123456789);

// Simulacion de Monte Carlo con std::mt19937_64 (Mersenne Twister 64-bit por hilo)
MonteCarloResult montecarlo_pi_mt19937(uint64_t samples, int num_threads = 1, uint64_t base_seed = 123456789);

#endif // MONTECARLO_PI_HPP
