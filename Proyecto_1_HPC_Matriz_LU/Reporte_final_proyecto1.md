
El objetivo del **Proyecto 1** es diseñar e implementar un programa modular y eficiente en C++17 que calcule el determinante de una matriz cuadrada $A \in \mathbb{R}^{n \times n}$ mediante la **factorización LU (método de Doolittle)** paralelizada con **OpenMP**, siguiendo los principios de cómputo de alto rendimiento (HPC).

Matemáticamente:
1. Se factoriza $A = L \cdot U$, donde:
   - $L$ es triangular inferior con unos en la diagonal principal ($l_{ii} = 1$).
   - $U$ es triangular superior con la diagonal libre.
2. Por propiedades del determinante:
   $$\det(A) = \det(L \cdot U) = \det(L) \cdot \det(U)$$
3. Dado que $L$ es triangular con $1$s en la diagonal:
   $$\det(L) = \prod_{i=1}^{n} l_{ii} = 1$$
4. Como $U$ es triangular superior:
   $$\det(U) = \prod_{i=1}^{n} u_{ii}$$
5. Por lo tanto:
   $$\det(A) = \prod_{i=1}^{n} u_{ii}$$

Enfoque por etapas: (doolittle outer-product)
Reorganiza el cálculo de A = L ⋅ U en pasos secuenciales \(k = 0, 1, \dots, n-1\), permitiendo que en cada etapa las operaciones sobre filas y columnas independientes se ejecuten de forma concurrente.
A diferencia de la versión secuencial clásica (que calcula elemento por elemento mediante productos punto), el enfoque por etapas trabaja sobre bloques o vectores completos de la submatriz restante, maximizando el paralelismo de datos.

Enfoque por olas: (anti-diagonal / wavefront)
En modelos modernos como OpenMP (usando depend), el patrón wavefront no requiere programar las diagonales a mano; el planificador arma la ola automáticamente según las dependencias de lectura y escritura de cada bloque.

> 1. **Paralelización por Etapa $k$ (Filas de $U$ y Columnas de $L$):**
>    Para cada paso $k \in [0, n-1]$, primero se calcula la fila $k$ de $U$ (o el pivote $u_{kk}$), y luego se calculan en paralelo los elementos de la columna $k$ de $L$ e iteraciones de la fila $k$ de $U$. Tiene granularidad gruesa a media por etapa y barrera implícita por paso de bucle exterior.
> 2. **Paralelización por Olas / Frentes de Onda Antidiagonales ($2n-1$ pasos):**
>    Agrupa elementos $(i, j)$ donde $i + j = s$ para ser calculados concurrentemente por los hilos en cada paso $s \in [1, 2n-1]$. Requiere control estricto de pasos y sincronización (`#pragma omp barrier`).

> - **Wavefront / Anti-diagonales ($2n-1$ pasos):** Se aplica exclusivamente a la **Factorización LU**.
> - **Paralelismo por Columnas:** Se aplica a la **Sustitución hacia adelante ($LY=I$)** y a la **Sustitución hacia atrás ($UX=Y$)**. En cada paso, cada columna de la matriz solución es completamente desacoplada e independiente de las demás, logrando un balance de carga perfecto y escalabilidad máxima.

---

## Entorno de Ejecución

Procesador (CPU): AMD Ryzen 5 6600H with Radeon Graphics (6 núcleos físicos, 12 hilos lógicos SMT).
• Memoria Principal (RAM): 14.85 GiB instalados (~10.6–10.7 GiB disponibles para espacio de usuario).
• Memoria Compartida POSIX (/dev/shm): 7.5 GiB montados sobre sistema de archivos temporal en
memoria (tmpfs).
• Almacenamiento Secundario: Unidad de estado sólido NVMe (/dev/nvme0n1p3).
• Sistema Operativo y Entorno: Fedora Linux 45 (KDE Plasma Desktop Edition) x86_64
• Compilador y Banderas: g++ (GCC) 15.2.0, estándar C++17, compilado con optimización -O3 -Wall
-Wextra -std=c++17 y enlazado contra las bibliotecas del sistema -lrt -lpthread.

---


## 1. Fundamentos Matemáticos y Estrategias de Paralelización

### A. Factorización LU (Doolittle)
Factoriza una matriz cuadrada $A \in \mathbb{R}^{n \times n}$ en:
$$A = L \cdot U$$
- $L$: Matriz triangular inferior con unos en la diagonal principal.
- $U$: Matriz triangular superior con diagonal libre.

**Estrategia Paralela (Wavefront / Anti-diagonales en $2n-1$ pasos):**
Las dependencias de Doolittle impiden paralelizar libremente por filas o columnas sin sincronización. Agrupando las celdas $(i, j)$ por frentes de onda o pasos de ola $s = i + j$ ($s \in [0, 2n-2]$):
- Para cualquier celda en el paso $s$, todos los términos requeridos $\sum l_{ik} u_{kj}$ y pivotes $u_{jj}$ provienen de pasos estrictamente anteriores ($< s$).
- Por ende, todas las celdas con $i + j = s$ son **mutuamente independientes** y se ejecutan concurrentemente con hilos OpenMP, sincronizándose al término de cada paso con una barrera (`#pragma omp barrier`).

### B. Cálculo del Determinante $\det(A)$
Por propiedades del determinante:
$$\det(A) = \det(L) \cdot \det(U) = 1 \cdot \prod_{i=0}^{n-1} u_{ii} = \prod_{i=0}^{n-1} u_{ii}$$

**Implementación:** reducción paralela `#pragma omp parallel for reduction(*:direct)` sobre la diagonal de $U$, con seguimiento de la paridad de signos negativos y detección de pivotes nulos (matriz singular $\Rightarrow \det(A)=0$).

**Nota numérica:** el producto directo en `double` puede desbordar para $n$ grande con entradas de magnitud $O(n)$; en ese caso `value = ±inf` y `sign` conserva el signo. El caso $4 \times 4$ de clase produce $\det(A)=210$.

### C. Inversión Matricial ($A X = I$)
Se resuelve en dos etapas:
1. **Sustitución hacia adelante ($L Y = I$):**
   Cada columna $j \in [0, n-1]$ satisface $L y_{:, j} = e_j$. Al no existir dependencias entre columnas, se paraleliza de forma desacoplada con `#pragma omp parallel for schedule(static)`.
2. **Sustitución hacia atrás ($U X = Y$):**
   Cada columna satisface $U x_{:, j} = y_{:, j}$, resuelta de abajo hacia arriba de manera independiente entre columnas con `#pragma omp parallel for schedule(static)`.

---

## Demostración del Caso $4 \times 4$ de Clase

Al ejecutar `./bin/lu_solver --demo`, se validaron las matrices idénticas a las notas de clase:

- **Matriz $L$ (Triangular inferior con $1$s en la diagonal):**
  $$\begin{pmatrix} 1 & 0 & 0 & 0 \\ 2 & 1 & 0 & 0 \\ -1 & 1 & 1 & 0 \\ 3 & 2 & 0 & 1 \end{pmatrix}$$
- **Matriz $U$ (Triangular superior):**
  $$\begin{pmatrix} 2 & 1 & -1 & 3 \\ 0 & 3 & 2 & 1 \\ 0 & 0 & 5 & 2 \\ 0 & 0 & 0 & 7 \end{pmatrix}$$
- **Determinante analítico:** $\det(A) = 2 \times 3 \times 5 \times 7 = \mathbf{210.0}$.
- **Errores de precisión numérica:**
  - Reconstrucción: $\|A - L \cdot U\|_F = 0.0000$
  - Sustitución hacia adelante: $\|L \cdot Y - I\|_F = 0.0000$
  - Inversión final: $\|A \cdot X - I\|_F = 1.30 \times 10^{-15}$

---

## Benchmark de Escalabilidad en AMD Ryzen 5 6600H

En matriz $256 \times 256$, la fase de inversión paralela por columnas mostró una aceleración casi lineal y superlineal en los núcleos físicos:

| Hilos ($p$) | $T_{LU}$ (ms) | Speedup LU | $T_{Inv}$ (ms) | Speedup Inv | $T_{Total}$ (ms) | Speedup Total | Eficiencia |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 26.51 | 1.06x | 86.20 | 1.25x | 112.71 | 1.20x | 120.1% |
| 2 | 15.25 | 1.84x | 45.37 | 2.37x | 60.63 | 2.23x | 111.7% |
| 4 | 9.55 | 2.93x | 24.67 | 4.35x | 34.21 | 3.96x | 98.9% |
| 6 | 7.34 | 3.82x | 16.00 | **6.71x** | 23.34 | **5.80x** | **96.7%** |
| 8 | 5.91 | **4.74x** | 15.67 | 6.85x | 21.58 | 6.27x | 78.4% |
| 12 | 32.86 | 0.85x | 13.50 | 7.96x | 46.35 | 2.92x | 24.3% |

> [!NOTE]
> Para la fase de inversión, 6 hilos obtienen un speedup de **6.71x** (eficiencia de 96.7%), coincidiendo exactamente con la recomendación de saturar los 6 núcleos físicos del procesador antes del overhead de SMT/Hyperthreading.

---

## Bibliografía

https://www.geeksforgeeks.org/dsa/doolittle-algorithm-lu-decomposition/
https://en.wikipedia.org/wiki/LU_decomposition#Doolittle_algorithm
https://mathonline.wikidot.com/the-algorithm-for-doolittle-s-method-for-lu-decompositions

https://www.ingenieria.unam.mx/pinilla/PE105117/pdfs/tema3/3-2_descomposicion_lu.pdf
https://www.sciencedirect.com/science/article/abs/pii/S009630030400219X
https://academicweb.nd.edu/~zxu2/acms60212-40212-S16/Lec-05-S16.pdf?utm_campaign=redirect&utm_medium=web&utm_source=www3.nd.edu

https://webspace.science.uu.nl/~bisse101/Book2/psc2_2.3.pdf
https://ieeexplore.ieee.org/document/7154772

https://netlib.org/lapack/explore-html/db/d04/group__getrf_gaea332d65e208d833716b405ea2a1ab69.html

https://riskhub.org/blogs/frobenius-norm-in-quantitative-finance