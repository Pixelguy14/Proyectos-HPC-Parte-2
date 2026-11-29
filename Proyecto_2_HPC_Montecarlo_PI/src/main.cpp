#include <iostream>
#include <string>
#include <vector>
#include <iomanip>
#include <omp.h>

#include "ran_reentrant.hpp"
#include "montecarlo_pi.hpp"
#include "timer.hpp"

/* En este código el objetivo es realizar una comparación de rendimiento entre diferentes
 * generadores de números aleatorios paralelizados con OMP para la estimación de π 
 * mediante el método de Monte Carlo. */

/**
 * @brief Ejecuta una comparación entre diferentes generadores de números aleatorios.
 *
 * @param samples Número de muestras para la simulación.
 * @param threads Número de hilos a utilizar.
 */
void run_comparison(uint64_t samples, int threads) {
    std::cout << "  COMPARACION DE GENERADORES REENTRANTES (NE = " << samples 
              << ", Hilos = " << threads << ")\n";

    MonteCarloResult r_ran2 = montecarlo_pi_ran2th(samples, threads);
    MonteCarloResult r_ran3 = montecarlo_pi_ran3th(samples, threads);
    MonteCarloResult r_mt   = montecarlo_pi_mt19937(samples, threads);

    std::cout << std::left << std::setw(32) << "Generador"
              << std::right << std::setw(16) << "Estimacion Pi"
              << std::setw(16) << "Error Abs"
              << std::setw(14) << "Tiempo (ms)"
              << std::setw(18) << "Rend (MPoints/s)" << "\n";
    std::cout << std::string(94, '-') << "\n";

    auto print_row = [](const MonteCarloResult& r) {
        std::cout << std::left << std::setw(32) << r.rng_name
                  << std::right << std::setw(16) << std::fixed << std::setprecision(8) << r.pi_estimate
                  << std::setw(16) << std::scientific << std::setprecision(4) << r.absolute_error
                  << std::setw(14) << std::fixed << std::setprecision(2) << r.elapsed_seconds * 1000.0
                  << std::setw(16) << std::fixed << std::setprecision(2) << r.mpoints_per_sec << "\n";
    };

    print_row(r_ran2);
    print_row(r_ran3);
    print_row(r_mt);
    std::cout << std::string(94, '-') << "\n";
}
/**
 * @brief Ejecuta una prueba de escalabilidad para evaluar el rendimiento del generador de números aleatorios.
 * @param sample_sizes Tamaños de muestra a evaluar.
 * @param thread_list Lista de números de hilos a evaluar.
 */
void run_scalability_benchmark(const std::vector<uint64_t>& sample_sizes,
                               const std::vector<int>& thread_list) {
    std::cout << "  BENCHMARK DE ESCALABILIDAD HPC (ran2th Reentrante)\n";

    for (uint64_t ne : sample_sizes) {
        std::cout << "\n--- Evaluando NE = " << ne << " muestras ---\n";
        std::cout << std::setw(8) << "Hilos"
                  << std::setw(14) << "Tiempo (ms)"
                  << std::setw(14) << "Speedup"
                  << std::setw(14) << "Eficiencia"
                  << std::setw(16) << "MPoints/s"
                  << std::setw(16) << "Estimacion Pi"
                  << std::setw(14) << "Error Abs" << "\n";
        std::cout << std::string(96, '-') << "\n";

        // Tiempo secuencial base (1 hilo)
        MonteCarloResult r_base = montecarlo_pi_ran2th(ne, 1);
        double t1 = r_base.elapsed_seconds;

        for (int p : thread_list) { // Iterar sobre el número de hilos
            MonteCarloResult r_p = (p == 1) ? r_base : montecarlo_pi_ran2th(ne, p);
            double tp = r_p.elapsed_seconds; // Tiempo con p hilos
            double sp = (tp > 0.0) ? (t1 / tp) : 0.0; // Speedup
            double eff = (p > 0) ? (sp / p) : 0.0; // Eficiencia

            std::cout << std::setw(8) << p
                      << std::setw(14) << std::fixed << std::setprecision(2) << tp * 1000.0
                      << std::setw(14) << std::fixed << std::setprecision(4) << sp
                      << std::setw(14) << std::fixed << std::setprecision(4) << eff
                      << std::setw(16) << std::fixed << std::setprecision(2) << r_p.mpoints_per_sec
                      << std::setw(16) << std::fixed << std::setprecision(8) << r_p.pi_estimate
                      << std::setw(14) << std::scientific << std::setprecision(3) << r_p.absolute_error << "\n";
        }
        std::cout << std::string(96, '-') << "\n";
    }
}

/**
 * @brief Función principal del programa.
 * @param argc Número de argumentos.
 * @param argv Array de argumentos.
 * @return Código de salida.
 */
int main(int argc, char** argv) {
    int threads = omp_get_max_threads();
    uint64_t samples = 100000000ULL; // 10^8 por defecto
    bool demo_only = false;
    bool compare_only = false;
    bool include_1e9 = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--demo") { // Ejecuta una demostración rápida con 10^7 muestras
            demo_only = true;
        } else if (arg == "--compare-rng") { // Compara ran2th, ran3th y mt19937_64
            compare_only = true;
        } else if (arg == "--include-1e9") { // Incluye NE = 10^9 en el benchmark de escalabilidad
            include_1e9 = true;
        } else if (arg == "--threads" && i + 1 < argc) { // Permite especificar el número de hilos OpenMP
            threads = std::atoi(argv[++i]);
        } else if (arg == "--samples" && i + 1 < argc) { // Permite especificar el número de muestras para la comparación de generadores
            samples = std::stoull(argv[++i]);
        } else if (arg == "--help" || arg == "-h") { // Muestra el menú de ayuda
            std::cout << "Uso: " << argv[0] << " [OPCIONES]\n"
                      << "  --demo            Ejecuta demostracion rapida (10^7 muestras)\n"
                      << "  --compare-rng     Compara ran2th, ran3th y mt19937_64\n"
                      << "  --include-1e9     Incluye NE = 10^9 en el benchmark\n"
                      << "  --samples <N>     Muestras NE para --compare-rng (default: 10^8)\n"
                      << "  --threads <P>     Numero de hilos OpenMP\n"
                      << "  --help            Muestra este menu\n\n"
                      << "Sin opciones, ejecuta el benchmark de escalabilidad.\n";
            return 0;
        } else {
            std::cerr << "Advertencia: argumento desconocido '" << arg << "' (ignorado).\n";
        }
    }

    if (threads < 1) {
        std::cerr << "Error: --threads debe ser >= 1 (recibido: " << threads << ").\n";
        return 1;
    }

    if (demo_only) {
        MonteCarloResult r = montecarlo_pi_ran2th(10000000ULL, threads);
        r.print();
        return 0;
    }

    if (compare_only) {
        run_comparison(samples, threads);
        return 0;
    }

    // Modo por defecto: benchmark de escalabilidad.
    std::vector<uint64_t> s_sweep = {1000000ULL, 10000000ULL, 100000000ULL};
    if (include_1e9) { // Agrega NE = 10^9 al conjunto de pruebas si se especifica la opción
        s_sweep.push_back(1000000000ULL);
    }
    std::vector<int> t_sweep = {1, 2, 4, 6, 8, 12};
    run_scalability_benchmark(s_sweep, t_sweep);

    return 0;
}
