#include <iostream>
#include <string>
#include <vector>
#include <iomanip>
#include <cstdlib>
#include <algorithm>
#include <sstream>
#include <omp.h>

#include "matrix.hpp"
#include "lu_wavefront.hpp"
#include "determinant.hpp"
#include "linear_solver.hpp"
#include "timer.hpp"

/**
 * @file main.cpp
 * @brief CLI del proyecto de factorizacion LU paralela.
 *
 * Modos:
 *   - Sin flags (default): benchmark de escalabilidad.
 *   - --demo:              demostracion 4x4 con la matriz de clase.
 */

namespace {

    /**
     * @brief RAII: guarda y restaura flags/precision/fill de un ostream.
     *
     * Evita que `std::fixed` o `setprecision` se filtren entre funciones.
     */
    class IostreamStateGuard {
    public:
        explicit IostreamStateGuard(std::ostream& os)
            : os_(os),
              flags_(os.flags()),
              precision_(os.precision()),
              fill_(os.fill()) {}

        ~IostreamStateGuard() {
            os_.flags(flags_);
            os_.precision(precision_);
            os_.fill(fill_);
        }

        IostreamStateGuard(const IostreamStateGuard&) = delete;
        IostreamStateGuard& operator=(const IostreamStateGuard&) = delete;

    private:
        std::ostream& os_;
        std::ios_base::fmtflags flags_;
        std::streamsize precision_;
        char fill_;
    };

    /**
     * @brief Genera la lista de hilos a medir en el benchmark.
     *
     * Siempre incluye 1 (baseline), potencias de 2 hasta max_threads,
     * y max_threads exacto si no es potencia de 2.
     *
     * @param[in] max_threads Cota superior de hilos a probar (tipicamente
     *                        el valor de --threads).
     * @return Lista ordenada de numeros de hilos.
     */
    std::vector<int> build_thread_sweep(int max_threads) {
        int max_p = std::min(omp_get_num_procs(), max_threads);
        if (max_p < 1) max_p = 1;
        std::vector<int> sweep;
        sweep.push_back(1);
        for (int p = 2; p <= max_p; p *= 2) {
            sweep.push_back(p);
        }
        if (sweep.back() != max_p) {
            sweep.push_back(max_p);
        }
        return sweep;
    }

    /**
     * @brief Parsea una lista explicita de hilos, por ejemplo "1,2,4,6,8,12".
     *
     * @param[in]  text Texto con enteros >= 1 separados por comas.
     * @param[out] out  Lista ordenada y sin duplicados.
     * @return true si el texto es valido; false en caso contrario.
     */
    bool parse_thread_list(const std::string& text, std::vector<int>& out) {
        out.clear();
        std::stringstream ss(text);
        std::string item;

        while (std::getline(ss, item, ',')) {
            if (item.empty()) return false;
            try {
                size_t pos = 0;
                int value = std::stoi(item, &pos);
                if (pos != item.size() || value < 1) return false;
                out.push_back(value);
            } catch (const std::exception&) {
                std::cerr << "Item invalido en --threads: '" << item << "'\n";
                return false;
            }
        }

        if (out.empty()) return false;
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return true;
    }

} // namespace

/**
 * @brief Demostracion con la matriz 4x4 de la clase.
 *
 * Ejecuta el pipeline completo (LU, det, inversion) e imprime todos los
 * resultados intermedios y los errores de verificacion en norma de
 * Frobenius. Sirve como smoke test visual.
 *
 * @param[in] num_threads Hilos OpenMP.
 */
void run_demo_4x4(int num_threads) {
    std::cout << "  DEMOSTRACION: MATRIZ 4x4 DE LA CLASE (DOOLITTLE LU)\n";

    Matrix A(4, 4);
    A(0, 0) =  2.0; A(0, 1) = 1.0; A(0, 2) = -1.0; A(0, 3) =  3.0;
    A(1, 0) =  4.0; A(1, 1) = 5.0; A(1, 2) =  0.0; A(1, 3) =  7.0;
    A(2, 0) = -2.0; A(2, 1) = 2.0; A(2, 2) =  8.0; A(2, 3) =  0.0;
    A(3, 0) =  6.0; A(3, 1) = 9.0; A(3, 2) =  1.0; A(3, 3) = 18.0;

    A.print("Matriz Original A");

    Matrix L, U;
    Timer timer_lu;
    timer_lu.start();
    bool lu_ok = lu_doolittle_wavefront_omp(A, L, U, num_threads);
    timer_lu.stop();

    if (!lu_ok) {
        std::cerr << "Error: Factorizacion LU fallo (matriz singular)." << std::endl;
        return;
    }

    L.print("Matriz L (Triangular Inferior, diagonal de 1s)");
    U.print("Matriz U (Triangular Superior)");
    timer_lu.print("Factorizacion LU por Wavefront (" + std::to_string(num_threads) + " hilos)");

    Matrix LU = Matrix::multiplicar(L, U, num_threads);
    double err_lu = Matrix::frobenius_norm_diff(A, LU);
    std::cout << "\n[Verificacion LU] Error Frobenius ||A - L*U|| = " << err_lu << "\n";

    Timer timer_det;
    timer_det.start();
    DeterminantResult det = calcular_determinante_omp(U, num_threads);
    timer_det.stop();
    det.print("Calculo del Determinante det(A)");
    timer_det.print("Determinante (" + std::to_string(num_threads) + " hilos)");

    Matrix Y, X;
    Timer timer_inv;
    timer_inv.start();
    bool inv_ok = invertir_matriz_lu(L, U, Y, X, num_threads);
    timer_inv.stop();

    if (inv_ok) {
        Y.print("Matriz Y (Solucion de LY = I)");
        X.print("Matriz X = A^-1 (Solucion de UX = Y)");
        timer_inv.print("Inversion completa LY=I y UX=Y (" + std::to_string(num_threads) + " hilos)");

        Matrix I = Matrix::identity(4);
        Matrix LY = Matrix::multiplicar(L, Y, num_threads);
        double err_ly = Matrix::frobenius_norm_diff(LY, I);
        std::cout << "[Verificacion Forward] Error ||L*Y - I|| = " << err_ly << "\n";

        Matrix AX = Matrix::multiplicar(A, X, num_threads);
        double err_ax = Matrix::frobenius_norm_diff(AX, I);
        std::cout << "[Verificacion Inversa] Error ||A*X - I|| = " << err_ax << "\n";
    }
}

/**
 * @brief Benchmark de escalabilidad: speedup y eficiencia vs hilos.
 *
 * Ejecuta LU secuencial (baseline) y luego barre `thread_list`
 * midiendo LU + inversion en cada uno. Reporta T, speedup T_1/T_p
 * y eficiencia speedup/p.
 *
 * @param[in] n            Dimension de la matriz.
 * @param[in] thread_list  Lista de hilos a probar (ver build_thread_sweep).
 */
void run_scalability_benchmark(int n, const std::vector<int>& thread_list) {
    IostreamStateGuard guard(std::cout);

    std::cout << "  BENCHMARK DE ESCALABILIDAD HPC (Matriz " << n << "x" << n << ")\n";
    std::cout << "Hardware detectado: " << omp_get_num_procs() << " CPUs, "
              << omp_get_max_threads() << " hilos max por defecto\n\n";

    std::cout << "Generando matriz aleatoria diagonalmente dominante de " << n << "x" << n << "...\n";
    Matrix A = Matrix::random(n, -10.0, 10.0, 42, true);

    // Baseline secuencial
    Matrix L_seq, U_seq;
    Timer t_seq;
    t_seq.start();
    lu_doolittle_secuencial(A, L_seq, U_seq);
    t_seq.stop();
    double t1_lu = t_seq.elapsed_seconds();

    Matrix Y_seq, X_seq;
    t_seq.start();
    invertir_matriz_lu(L_seq, U_seq, Y_seq, X_seq, 1);
    t_seq.stop();
    double t1_inv = t_seq.elapsed_seconds();

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Tiempo Secuencial Base (1 hilo):\n";
    std::cout << "  - Factorizacion LU: " << t1_lu * 1000.0 << " ms\n";
    std::cout << "  - Inversion (LY=I + UX=Y): " << t1_inv * 1000.0 << " ms\n";
    std::cout << "  - Total: " << (t1_lu + t1_inv) * 1000.0 << " ms\n\n";

    std::cout << std::setw(8) << "Hilos"
              << std::setw(14) << "T_LU (ms)"
              << std::setw(14) << "Speedup LU"
              << std::setw(14) << "T_Inv (ms)"
              << std::setw(14) << "Speedup Inv"
              << std::setw(14) << "T_Total (ms)"
              << std::setw(14) << "Speedup Tot"
              << std::setw(14) << "Eficiencia" << "\n";
    std::cout << std::string(106, '-') << "\n";

    for (int p : thread_list) { // ciclo que barre la lista de hilos para medir el doolittle y la inversion
        Matrix L, U, Y, X;
        Timer t_par_lu, t_par_inv;

        t_par_lu.start();
        lu_doolittle_wavefront_omp(A, L, U, p);
        if (!lu_doolittle_wavefront_omp(A, L, U, p)) {
            std::cerr << "Advertencia: LU singular en p=" << p << "\n";
        }
        t_par_lu.stop();
        double tp_lu = t_par_lu.elapsed_seconds();

        t_par_inv.start();
        invertir_matriz_lu(L, U, Y, X, p);
        t_par_inv.stop();
        double tp_inv = t_par_inv.elapsed_seconds();

        double tp_tot = tp_lu + tp_inv;
        double t1_tot = t1_lu + t1_inv;

        double sp_lu = t1_lu / tp_lu;
        double sp_inv = t1_inv / tp_inv;
        double sp_tot = t1_tot / tp_tot;
        double eff_tot = sp_tot / p;

        std::cout << std::setw(8) << p
                  << std::setw(14) << tp_lu * 1000.0
                  << std::setw(14) << sp_lu
                  << std::setw(14) << tp_inv * 1000.0
                  << std::setw(14) << sp_inv
                  << std::setw(14) << tp_tot * 1000.0
                  << std::setw(14) << sp_tot
                  << std::setw(14) << eff_tot << "\n";
    }
    std::cout << std::string(106, '-') << "\n";
}

/**
 * @brief Punto de entrada.
 *
 * Comportamiento:
 *   - Sin flags -> benchmark de escalabilidad (comportamiento por defecto).
 *   - --demo   -> solo demostracion 4x4.
 *
 * Flags:
 *   --demo          Demostracion 4x4 con la matriz de clase.
 *   --size N        Dimension de la matriz para el benchmark (default: 256).
 *   --threads P     Hilos para el demo / cota superior del sweep del benchmark.
 *   --help, -h      Muestra esta ayuda.
 *
 * @return 0 en exito, 1 si los argumentos son invalidos.
 */
int main(int argc, char** argv) {
    int threads = omp_get_max_threads();
    int size = 256;
    bool demo_only = false;
    std::vector<int> explicit_threads;

    for (int i = 1; i < argc; ++i) { // ciclo que barre los argumentos de la linea de comandos
        std::string arg = argv[i];
        if (arg == "--demo") {
            demo_only = true;
        } else if (arg == "--threads") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --threads requiere un valor entero o una lista.\n";
                return 1;
            }
            std::string value = argv[++i];
            if (value.find(',') != std::string::npos) {
                if (!parse_thread_list(value, explicit_threads)) {
                    std::cerr << "Error: --threads espera enteros >= 1 separados por comas "
                                 "(ej. 1,2,4,6,8,12).\n";
                    return 1;
                }
                threads = *std::max_element(explicit_threads.begin(), explicit_threads.end());
            } else {
                explicit_threads.clear();
                threads = std::atoi(value.c_str());
            }
        } else if (arg == "--size") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --size requiere un valor entero.\n";
                return 1;
            }
            size = std::atoi(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Uso: " << argv[0] << " [OPCIONES]\n"
                      << "  --demo          Ejecuta demostracion 4x4 con la matriz de clase\n"
                      << "  --size <N>      Dimension de la matriz para el benchmark (default: 256)\n"
                      << "  --threads <P|a,b,c>  Hilos del demo / cota del benchmark, o lista explicita\n"
                      << "  --help, -h      Muestra esta ayuda\n\n"
                      << "Sin opciones, ejecuta el benchmark de escalabilidad.\n";
            return 0;
        } else {
            std::cerr << "Advertencia: argumento desconocido '" << arg << "' (ignorado).\n";
        }
    }

    if (size < 1) {
        std::cerr << "Error: --size debe ser >= 1 (recibido: " << size << ").\n";
        return 1;
    }
    if (threads < 1) {
        std::cerr << "Error: --threads debe ser >= 1 (recibido: " << threads << ").\n";
        return 1;
    }

    if (demo_only) {
        run_demo_4x4(threads);
        return 0;
    }

    // Default: benchmark.
    std::vector<int> sweep = explicit_threads.empty()
                                 ? build_thread_sweep(threads)
                                 : explicit_threads;
    run_scalability_benchmark(size, sweep);
    return 0;
}
