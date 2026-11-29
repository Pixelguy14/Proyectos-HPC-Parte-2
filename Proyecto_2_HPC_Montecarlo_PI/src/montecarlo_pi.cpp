#include "montecarlo_pi.hpp"
#include "ran_reentrant.hpp"
#include "timer.hpp"

#include <cmath>
#include <iostream>
#include <iomanip>
#include <random>
#include <omp.h>

/**
 * @brief Imprime los resultados del cálculo de Pi.
 * 
 * @param res Referencia al resultado del cálculo.
 */
void MonteCarloResult::print() const {
    std::cout << "--------------------------------------------------------\n";
    std::cout << " Generador:           " << rng_name << "\n";
    std::cout << " Muestras (NE):       " << total_samples << "\n";
    std::cout << " Aciertos (EE):       " << hits << "\n";
    std::cout << " Hilos OpenMP:        " << num_threads << "\n";
    std::cout << " Estimacion de Pi:    " << std::setprecision(10) << std::fixed << pi_estimate << "\n";
    std::cout << " Valor Exacto Pi:     " << std::setprecision(10) << std::fixed << PI_EXACT << "\n";
    std::cout << " Error Absoluto:      " << std::scientific << std::setprecision(6) << absolute_error << "\n";
    std::cout << " Error Relativo (%):  " << std::fixed << std::setprecision(6) << relative_error_pct << " %\n";
    std::cout << " Tiempo Transcurrido: " << std::fixed << std::setprecision(4) << elapsed_seconds * 1000.0 << " ms (" 
              << elapsed_seconds << " s)\n";
    std::cout << " Rendimiento:         " << std::fixed << std::setprecision(2) << mpoints_per_sec << " MPoints/s\n";
    std::cout << "--------------------------------------------------------\n";
}

/**
 * @brief Calcula Pi usando el método de Monte Carlo con el generador ran2th.
 * 
 * @param samples Número de muestras a generar.
 * @param num_threads Número de hilos OpenMP a utilizar.
 * @param base_seed Semilla base para la inicialización de los generadores.
 * @return MonteCarloResult Estructura con los resultados del cálculo.
 */
MonteCarloResult montecarlo_pi_ran2th(uint64_t samples, int num_threads, long base_seed) {
    MonteCarloResult res;
    res.total_samples = samples;
    res.num_threads = num_threads;
    res.rng_name = "ran2th (L'Ecuyer Reentrante)";

    // Entradas degeneradas: corrida vacia coherente, sin NaN ni division por cero.
    if (samples == 0 || num_threads <= 0) {
        res.hits = 0;
        res.pi_estimate = 0.0;
        res.absolute_error = PI_EXACT;
        res.relative_error_pct = 100.0;
        res.elapsed_seconds = 0.0;
        res.mpoints_per_sec = 0.0;
        return res;
    }

    uint64_t ee_total = 0;
    Timer timer;
    timer.start();

    // Sección paralela con OpenMP para la simulación de Monte Carlo
    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        Ran2State state;
        // Salto de dispersion por hilo con numero primo grande
        long thread_seed = base_seed + static_cast<long>(tid) * 104729L;
        ran2th_init(&state, thread_seed);

        // Seccion paralela para el bucle de muestreo
        #pragma omp for reduction(+:ee_total) schedule(static) 
        for (uint64_t i = 0; i < samples; ++i) {
            double x = ran2th(&state);
            double y = ran2th(&state);
            if (x * x + y * y <= 1.0) {
                ee_total++;
            }
        }
    }

    timer.stop();
    res.elapsed_seconds = timer.elapsed_seconds();
    res.hits = ee_total;
    res.pi_estimate = 4.0 * (static_cast<double>(ee_total) / static_cast<double>(samples)); // Estimacion de Pi
    res.absolute_error = std::abs(res.pi_estimate - PI_EXACT);
    res.relative_error_pct = (res.absolute_error / PI_EXACT) * 100.0;
    res.mpoints_per_sec = (static_cast<double>(samples) /
                           (res.elapsed_seconds > 0.0 ? res.elapsed_seconds : 1e-12)) / 1e6; // Millones de puntos por segundo

    return res;
}

MonteCarloResult montecarlo_pi_ran3th(uint64_t samples, int num_threads, long base_seed) {
    MonteCarloResult res;
    res.total_samples = samples;
    res.num_threads = num_threads;
    res.rng_name = "ran3th (Knuth Substractivo Reentrante)";

    // Entradas degeneradas: corrida vacia coherente, sin NaN ni division por cero.
    if (samples == 0 || num_threads <= 0) {
        res.hits = 0;
        res.pi_estimate = 0.0;
        res.absolute_error = PI_EXACT;
        res.relative_error_pct = 100.0;
        res.elapsed_seconds = 0.0;
        res.mpoints_per_sec = 0.0;
        return res;
    }

    uint64_t ee_total = 0;
    Timer timer;
    timer.start();

    // Sección paralela con OpenMP para la simulación de Monte Carlo
    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        Ran3State state;
        long thread_seed = base_seed + static_cast<long>(tid) * 104729L;
        ran3th_init(&state, thread_seed);

        // Seccion paralela para el bucle de muestreo
        #pragma omp for reduction(+:ee_total) schedule(static)
        for (uint64_t i = 0; i < samples; ++i) {
            double x = ran3th(&state);
            double y = ran3th(&state);
            if (x * x + y * y <= 1.0) {
                ee_total++;
            }
        }
    }

    timer.stop();
    res.elapsed_seconds = timer.elapsed_seconds();
    res.hits = ee_total;
    res.pi_estimate = 4.0 * (static_cast<double>(ee_total) / static_cast<double>(samples)); // Estimacion de Pi
    res.absolute_error = std::abs(res.pi_estimate - PI_EXACT);
    res.relative_error_pct = (res.absolute_error / PI_EXACT) * 100.0;
    res.mpoints_per_sec = (static_cast<double>(samples) /
                           (res.elapsed_seconds > 0.0 ? res.elapsed_seconds : 1e-12)) / 1e6; // Millones de puntos por segundo

    return res;
}

MonteCarloResult montecarlo_pi_mt19937(uint64_t samples, int num_threads, uint64_t base_seed) {
    MonteCarloResult res;
    res.total_samples = samples;
    res.num_threads = num_threads;
    res.rng_name = "std::mt19937_64 (Mersenne Twister)";

    // Entradas degeneradas: corrida vacia coherente, sin NaN ni division por cero.
    if (samples == 0 || num_threads <= 0) {
        res.hits = 0;
        res.pi_estimate = 0.0;
        res.absolute_error = PI_EXACT;
        res.relative_error_pct = 100.0;
        res.elapsed_seconds = 0.0;
        res.mpoints_per_sec = 0.0;
        return res;
    }

    uint64_t ee_total = 0;
    Timer timer;
    timer.start();

    // Sección paralela con OpenMP para la simulación de Monte Carlo
    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        uint64_t thread_seed = base_seed + static_cast<uint64_t>(tid) * 104729ULL;
        std::mt19937_64 rng(thread_seed);
        std::uniform_real_distribution<double> dist(0.0, 1.0);

        // Seccion paralela para el bucle de muestreo
        #pragma omp for reduction(+:ee_total) schedule(static)
        for (uint64_t i = 0; i < samples; ++i) {
            double x = dist(rng);
            double y = dist(rng);
            if (x * x + y * y <= 1.0) {
                ee_total++;
            }
        }
    }

    timer.stop();
    res.elapsed_seconds = timer.elapsed_seconds();
    res.hits = ee_total;
    res.pi_estimate = 4.0 * (static_cast<double>(ee_total) / static_cast<double>(samples)); // Estimacion de Pi
    res.absolute_error = std::abs(res.pi_estimate - PI_EXACT);
    res.relative_error_pct = (res.absolute_error / PI_EXACT) * 100.0;
    res.mpoints_per_sec = (static_cast<double>(samples) /
                           (res.elapsed_seconds > 0.0 ? res.elapsed_seconds : 1e-12)) / 1e6; // Millones de puntos por segundo

    return res;
}
