# Paralelización y OpenMP

## 1. Idea central
La paralelización busca ejecutar partes independientes de un programa al mismo tiempo para reducir tiempo. No todo problema vale la pena paralelizar: hay que analizar dependencias, granularidad, comunicación, sincronización, overhead y límites físicos.

- **Concurrencia:** tareas compiten por recursos.
- **Paralelismo:** tareas se ejecutan simultáneamente sin cruzarse.
- **Multicore:** varios núcleos en un chip; se programa con hilos/OpenMP.
- **Many-core/GPU:** miles de núcleos; se programa con CUDA, OpenCL, HIP/ROCm, etc.
- **Memoria compartida:** hilos comparten código/datos; usan `pthreads` u **OpenMP**.
- **Memoria distribuida:** procesos con memoria propia; se usa MPI/clusters.
- **Multiproceso:** `fork/exec`, `posix_spawn`, IPC, memoria compartida, mutex/semáforos.

## 2. Procesos, hilos y arquitectura
- Un **proceso** tiene: código/texto, datos y pila.
- Los **hilos** de un proceso comparten código y datos, pero cada uno tiene su pila, registros, PC y SP.
- El SO planifica hilos; el kernel mapea hilos de usuario a hilos del kernel. Existe afinidad de hilos.
- **UMA:** todos los procesadores acceden a memoria con latencia similar.
- **NUMA:** la latencia depende de la localidad; es común en HPC. El cuello de botella suele ser el acceso a memoria/caché.
- Jerarquía de memoria: registros → L1/L2/L3 → RAM → almacenamiento. Más lento = más latencia.
- El manejo de caché, crossbar, north/south bridge e IPC afectan el rendimiento paralelo.
- **Hiperthreading:** núcleos lógicos; útil para ocultar latencias, no para SIMD puro. No sustituye núcleos físicos.

## 3. Metodología de paralelización
1. Entender el problema y la solución.
2. Descomponer en módulos/tareas lógicas: lectura, cálculo, E/S, etc.
3. Construir el **grafo de dependencias funcionales**.
4. Detectar iteraciones/tareas independientes.
5. Elegir modelo: hilos, procesos, OpenMP, GPU.
6. Medir tiempos, speedup, overhead y uso de CPU.
7. Verificar que valga la pena.

Ejemplos clave:
- Paralelizable:  
  `for(i=0;i<n;i++) a[i]=b[i]+c[i];`
- Secuencial por dependencia:  
  `for(i=1;i<n;i++) a[i]=b[i-1]+a[i-1];`

**Granularidad:** preferir paralelizar el ciclo externo para crear menos hilos y reducir overhead. Paralelizar el ciclo interno puede crear demasiados `pthread_create`.

## 4. OpenMP esencial
Compilación típica:
```bash
gcc -fopenmp programa.c -o programa
```

### Directivas principales
```c
#include <omp.h>

#pragma omp parallel
{
    printf("Hilo %d de %d\n",
           omp_get_thread_num(),
           omp_get_num_threads());
}
```

```c
#pragma omp parallel for
for (i = 0; i < n; i++) {
    c[i] = a[i] + b[i];
}
```

```c
#pragma omp parallel for private(j)
for (i = 0; i < n; i++) {
    for (j = 0; j < n; j++) {
        c[i*n+j] = a[i*n+j] + b[i*n+j];
    }
}
```
El índice del `for` paralelo es privado por defecto; las variables internas pueden necesitar `private`.

### Reducción
Para acumuladores:
```c
tmp = 0.0;
#pragma omp parallel for reduction(+:tmp)
for (i = 0; i < n; i++) {
    tmp += M[i] * V[i];
}
```
`reduction` crea parciales por hilo y los combina. `critical` serializa la sección y suele eliminar el paralelismo.

### Secciones / MPMD
```c
#pragma omp sections
{
    #pragma omp section
        a = fun1();

    #pragma omp section
        e = fun5();
}
```
Útil cuando hay tareas distintas con dependencias resueltas por pasos.

### Funciones y variables de entorno
- `omp_get_thread_num()`
- `omp_get_num_threads()`
- `omp_get_wtime()` para medir tiempos.
- `export OMP_NUM_THREADS=4`
- `export OMP_PROC_BIND=true`
- `export OMP_PLACES="{7}"` para fijar hilos a núcleos.
- `num_threads(n)` en la directiva.
- Hilos físicos vs virtuales: no esperar speedup ilimitado; saturar núcleos físicos suele ser el óptimo.

## 5. Patrones vistos
- Suma de vectores/matrices.
- Producto punto con `reduction`.
- Multiplicación de matrices: mejor paralelizar el ciclo externo; acceso secuencial a memoria.
- Integral por sumas de Riemann; pasar función como apuntador y usar reducción.
- Criba de Eratóstenes: encontrar el siguiente primo es secuencial; **tachar múltiplos** es paralelizable.
- Monte Carlo para π: `π ≈ 4·EE/NE`.
  - `rand()` no es reentrante.
  - No usar variables globales/static en funciones reentrantes.
  - Pasar el estado/semilla como argumento; usar `ran2` adaptado por hilo.
- Factorización LU/Doolittle: grafo de dependencias por “olas”; para \(n\times n\) hay \(2n-1\) pasos. Resolver \(AX=1\) con \(A=LU\), \(Ly=1\), \(UX=y\). Determinante: \(\det(A)=\prod U_{ii}\).

## 6. Rendimiento, speedup y Ley de Amdahl
Aceleración:
\[
\phi(n,p)=\frac{T(n,1)}{T(n,p)}
\]

Con overhead \(\omega\):
\[
T(n,p)=\sigma(n)+\frac{\rho(n)}{p}+\omega(n)
\]

Ley de Amdahl:
\[
S(n,p)\le \frac{1}{f+\frac{1-f}{p}}
\]
donde \(f\) es la fracción secuencial. Máximo teórico:
\[
S_{\max}\le \frac{1}{f}
\]

Ejemplos:
- 75% paralelo → \(f=0.25\), \(p=98\): \(S\le 1/(0.25+0.75/98)\approx 3.88\).
- 2% secuencial → \(f=0.02\): \(S_{\max}\le 50\).
- Si \(f=0.72\), máximo teórico \(\approx 1.4\); paralelizar más allá de cierto punto no compensa.

**Efecto Amdahl:** al crecer \(n\), si la parte paralela tiene mayor complejidad que la secuencial, \(f\to 0\) y mejora la aceleración.

### TurboBoost
\[
H=\frac{F_{\text{turbo}}}{F_{\text{base}}}
\]
\[
S(n,p)\le \frac{H}{f+\frac{1-f}{p}}
\]
Ejemplo: Xeon 16 núcleos, 2.3→3.8 GHz, \(f=0.15\):
- Sin TB: \(S\le 4.92\)
- Con TB: \(S\le 8.13\)

La aceleración puede superar el número de núcleos por TurboBoost. Hay que reportar speedup con y sin turbo, frecuencia base y turbo.

## 7. Buenas prácticas y errores comunes
- Medir con `omp_get_wtime()`, no solo `time`.
- Comparar tiempos con 1 hilo y con \(p\) hilos.
- No paralelizar si el overhead supera la ganancia.
- Evitar condiciones de carrera; usar `reduction`, `critical`, `atomic` o sincronización adecuada.
- Preferir reducciones a secciones críticas.
- Cuidar acceso a memoria y localidad de caché.
- No usar funciones no reentrantes en hilos.
- Recordar que la depuración paralela no es determinista.
- El límite práctico suele ser núcleos físicos; hiperthreading no duplica rendimiento.
- GPU/many-core: solo si el problema es SIMD/SPMD y tiene alta granularidad fina; OpenCL garantiza ejecución, no eficiencia.

## 8. Entorno de Ejecución

Procesador (CPU): AMD Ryzen 5 6600H with Radeon Graphics (6 núcleos físicos, 12 hilos lógicos SMT).
• Memoria Principal (RAM): 14.85 GiB instalados (~10.6–10.7 GiB disponibles para espacio de usuario).
• Memoria Compartida POSIX (/dev/shm): 7.5 GiB montados sobre sistema de archivos temporal en
memoria (tmpfs).
• Almacenamiento Secundario: Unidad de estado sólido NVMe (/dev/nvme0n1p3).
• Sistema Operativo y Entorno: Fedora Linux 45 (KDE Plasma Desktop Edition) x86_64
• Compilador y Banderas: g++ (GCC) 15.2.0, estándar C++17, compilado con optimización -O3 -Wall
-Wextra -std=c++17 y enlazado contra las bibliotecas del sistema -lrt -lpthread.

## 9. Compilar los reportes finales 

pandoc Proyecto_1_HPC_Matriz_LU/Reporte_final_proyecto1_2.md \
  -o Proyecto_1_HPC_Matriz_LU.pdf \
  --pdf-engine=xelatex \
  --resource-path=.:Proyecto_1_HPC_Matriz_LU \
  -V geometry:margin=2cm \
  -V header-includes="\usepackage{graphicx}"

pandoc Proyecto_2_HPC_Montecarlo_PI/Reporte_final_proyecto2_2.md \
  -o Proyecto_2_HPC_Montecarlo_PI.pdf \
  --pdf-engine=xelatex \
  --resource-path=.:Proyecto_2_HPC_Montecarlo_PI \
  -V geometry:margin=2cm \
  -V header-includes="\usepackage{graphicx}"
