#ifndef TIMER_HPP
#define TIMER_HPP

#include <omp.h>
#include <string>
#include <iostream>

/**
 * @brief Clase para medir el tiempo de ejecución.
 * 
 * Utiliza omp_get_wtime() para obtener tiempos de alta resolución.
 */
class Timer {
private:
    double start_time;
    double end_time;
    bool running;

public:
    Timer() : start_time(0.0), end_time(0.0), running(false) {}

    void start() { 
        start_time = omp_get_wtime();
        running = true;
    }

    void stop() {
        end_time = omp_get_wtime();
        running = false;
    }

    double elapsed_seconds() const {
        if (running) {
            return omp_get_wtime() - start_time;
        }
        return end_time - start_time;
    }

    double elapsed_ms() const {
        return elapsed_seconds() * 1000.0;
    }

    void print(const std::string& label) const {
        std::cout << "[Tiempo] " << label << ": " << elapsed_ms() << " ms (" 
                  << elapsed_seconds() << " s)\n";
    }
};

#endif // TIMER_HPP
