# Proyecto 1: Factorización LU (Doolittle), Determinante e Inversión Matricial con OpenMP

Este proyecto implementa en C++17 una solución de Cómputo de Alto Rendimiento (HPC) para la descomposición matricial de Doolittle ($A = L \cdot U$), el cómputo de su determinante ($\det(A)$) y la inversión matricial ($A^{-1}$ vía $AX = I$), aplicando paralelismo con **OpenMP** y diseño para arquitecturas multinúcleo con memoria compartida (ej. AMD Ryzen 5 6600H).

---

## Requisitos del Sistema y Compilación

- **Compilador:** `g++` (GCC) versión 9+ con soporte C++17 y OpenMP (`-fopenmp`).
- **Bibliotecas del sistema:** `pthread`, `rt` (POSIX realtime).
- **Entorno recomendado:** Linux x86_64 (ej. Fedora, Ubuntu, Debian, Arch).

### Compilar Todo:
```bash
cd Proyecto_1_HPC_Matriz_LU
make clean && make -j$(nproc)
```
Esto genera tres binarios en la carpeta `bin/`:
- `bin/lu_solver`: Ejecutable principal CLI para demostración y benchmark.
- `bin/run_tests`: Tests núcleo (LU, determinante e inversión).
- `bin/run_tests_extra`: Tests de utilidades (producto, Frobenius y generador aleatorio).

---

## Instrucciones de Ejecución

### A. Ejecutar Pruebas Automatizadas
Verifica el caso de prueba $4 \times 4$ de clase, la matriz identidad y la detección de matrices singulares:
```bash
make test
# O directamente:
./bin/run_tests
./bin/run_tests_extra
```

### B. Ejecutar Demostración del Caso $4 \times 4$
Muestra las matrices paso a paso ($A$, $L$, $U$, $Y$, $X = A^{-1}$), los tiempos de ejecución y las normas de error Frobenius ($\|A - LU\|$, $\|LY - I\|$, $\|AX - I\|$):
```bash
make demo
# O directamente:
./bin/lu_solver --demo
```

### C. Ejecutar Benchmark de Escalabilidad HPC
Realiza un barrido de hilos midiendo tiempos, Speedup y Eficiencia para matrices medianas/grandes:
```bash
make benchmark
# O personalizado especificando dimensión de matriz:
./bin/lu_solver --size 512
```

### D. Ejecución Completa con Opciones Personalizadas
```bash
./bin/lu_solver [OPCIONES]
```

**Parámetros disponibles:**
- `--demo`: Ejecuta únicamente la demostración con la matriz $4 \times 4$ analítica de clase.
- `--size <N>`: Especifica el orden $N$ de la matriz cuadrada del benchmark (por defecto: `256`).
- `--threads <P|a,b,c>`: Hilos OpenMP para el demo y cota superior del barrido del benchmark, o una lista explícita de hilos para el benchmark (por defecto: máximo disponible en el CPU).
- `--help` o `-h`: Muestra el menú de ayuda.

Sin opciones, se ejecuta el benchmark de escalabilidad.

**Ejemplos:**
```bash
# Benchmark 512x512 con 6 hilos (barrido {1,2,4,6}):
./bin/lu_solver --size 512 --threads 6

# Benchmark 256x256 con una lista explícita de hilos:
./bin/lu_solver --size 256 --threads 1,2,4,6,8,12
```

---

## 5. Control de Variables de Entorno OpenMP

Para maximizar el rendimiento según las recomendaciones de `Resumen_OMP.md`:
```bash
# Fijar 6 hilos fisicos (evitando saturacion en SMT/Hyperthreading)
export OMP_NUM_THREADS=6

# Fijar afinidad de hilos a nucleos fisicos
export OMP_PROC_BIND=true
export OMP_PLACES=cores

# Ejecutar el solucionador
./bin/lu_solver --size 256
```
