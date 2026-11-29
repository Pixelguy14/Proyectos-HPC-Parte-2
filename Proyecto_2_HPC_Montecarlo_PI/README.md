# Proyecto 2: Estimación de $\pi$ por Monte Carlo con Generadores Reentrantes y OpenMP

Este proyecto implementa en C++17 una solución de Cómputo de Alto Rendimiento (HPC) para la estimación de $\pi$ mediante simulación de **Monte Carlo**, resolviendo el problema fundamental de la **no-reentrancia** en generadores de números pseudoaleatorios (RNG) para arquitecturas multinúcleo con memoria compartida.

---

## Compilación y Requisitos

- **Compilador:** `g++` (GCC) versión 9+ con soporte C++17 y OpenMP (`-fopenmp`).
- **Bibliotecas:** `pthread`, `rt` (POSIX realtime).

```bash
cd Proyecto_2_HPC_Montecarlo_PI
make clean && make -j$(nproc)
```
Genera los binarios en `bin/`:
- `bin/montecarlo_solver`: Ejecutable CLI principal.
- `bin/run_tests`: Suite de verificación automatizada.

---

## Instrucciones de Ejecución

### A. Ejecutar Pruebas Automatizadas
Verifica determinismo de semillas, dispersión entre hilos, rango uniforme $(0, 1)$, momentos estadísticos y convergencia hacia $\pi$:
```bash
make test
# O directamente:
./bin/run_tests
```

### B. Comparar Generadores de Números Pseudoaleatorios
Compara `ran2th`, `ran3th` y `std::mt19937_64` en tiempo, precisión y tasa de generación (MPoints/s):
```bash
make compare
# O con parámetros personalizados:
./bin/montecarlo_solver --compare-rng --samples 100000000 --threads 6
```

### C. Ejecutar Benchmark de Escalabilidad HPC
Sin argumentos se ejecuta el benchmark de escalabilidad sobre $N_E \in \{10^6, 10^7, 10^8\}$ y $1, 2, 4, 6, 8, 12$ hilos, imprimiendo los resultados en la salida estándar:
```bash
make benchmark
# O incluyendo NE = 10^9:
./bin/montecarlo_solver --include-1e9
```

### D. Ejecución Personalizada
```bash
./bin/montecarlo_solver --demo --threads 6
```
Opciones disponibles:
- `--demo`: Ejecución rápida demostrativa con $10^7$ muestras.
- `--compare-rng`: Comparativa tripartita de generadores pseudoaleatorios.
- `--include-1e9`: Incluye $N_E = 10^9$ en el benchmark.
- `--samples <N>`: Número total de muestras para `--compare-rng` (soporta valores mayores a $2 \times 10^9$ mediante `uint64_t`).
- `--threads <P>`: Número de hilos OpenMP.
- `--help`: Muestra el menú de ayuda.

Sin opciones, el modo por defecto es el benchmark de escalabilidad.
