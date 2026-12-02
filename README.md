# Proyectos de Tópicos Selectos de Cómputo de Alto Rendimiento

En este repositorio se almacenan dos proyectos que utilizan OpenMP en C++ para paralelizar el comportamiento de los programas.

El primer proyecto busca la descomposición matricial, el determinante y la inversión para matrices LU con una solución paralela empleando el patrón **wavefront** (frentes de onda antidiagonales).

El segundo proyecto busca realizar la estimación de $\pi$ mediante simulación de **Monte Carlo** empleando generadores de números pseudoaleatorios (RNG) no reentrantes para su uso en multiples hilos.

---

## Requisitos del Sistema y Compilación

- **Compilador:** `g++` (GCC) versión 9+ con soporte C++17 y OpenMP (`-fopenmp`).
- **Bibliotecas del sistema:** `pthread`, `rt` (POSIX realtime).
- **Entorno recomendado:** Linux x86_64 (ej. Fedora, Ubuntu, Debian, Arch).

los reportes se encuentran respectivamente en:

# Proyecto 1 HPC Matriz LU

[Proyecto 1 HPC Matriz LU](Proyecto_1_HPC_Matriz_LU.pdf)

# Proyect 2 HPC Montecarlo PI

[Proyecto 2 HPC Montecarlo PI](Proyecto_2_HPC_Montecarlo_PI.pdf)