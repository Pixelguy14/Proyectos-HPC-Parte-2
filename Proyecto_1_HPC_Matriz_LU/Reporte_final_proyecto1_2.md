\noindent
\begin{minipage}[c]{0.23\textwidth}
  \centering
  \includegraphics[width=\linewidth]{/home/pixel/Documents/2026/Cinvestav_CS_2026_1/Unidad_1/Topicos_HPC_1/Proyectos_Amilcar/Proyecto_2_HPC_Montecarlo_PI/include/cinves_logo.png}
\end{minipage}
\hfill
\begin{minipage}[c]{0.73\textwidth}
  {\Huge \textbf{Proyecto 1}}\\[0.3cm]
  \textbf{Centro de Investigación y de Estudios Avanzados del Instituto Politécnico Nacional}\\
  Unidad Zacatenco - Departamento de Computación\\[0.3cm]
  \textbf{Tópicos selectos: Cómputo de alto desempeño I}\\
  Dr. Amilcar Meneses Viveros\\[0.3cm]
  José Julián Sierra Álvarez\\
  \textit{Maestría en Ciencias en Computación}
\end{minipage}
\vspace{0.5cm}
\hrule
\vspace{0.5cm}

---

# Proyecto 1: Factorización LU (Doolittle), Determinante e Inversión Matricial con OpenMP

## 1. Introducción

El determinante y la inversa de una matriz cuadrada $A \in \mathbb{R}^{n \times n}$ son operaciones fundamentales en el cómputo científico, con aplicaciones directas en la resolución de sistemas lineales, el análisis de estabilidad estructural, la interpolación numérica y la estimación de números de condición [6]. Para matrices densas de tamaño moderado-grande, los métodos directos basados en la descomposición LU constituyen el estándar tanto en implementaciones secuenciales como paralelas [7], [8]. El paquete de referencia LAPACK implementa esta descomposición en la rutina `getrf`, ampliamente utilizada como *benchmark* en la literatura de cómputo de alto rendimiento (HPC) [9].

La complejidad asintótica de la factorización LU es $\mathcal{O}(n^3)$, mientras que el determinante y la inversión a partir de los factores tienen coste $\mathcal{O}(n)$ y $\mathcal{O}(n^3)$ respectivamente. Dada esta carga computacional, la paralelización resulta indispensable en arquitecturas multinúcleo modernas. Sin embargo, la descomposición LU presenta un reto particular: sus dependencias de datos son intrínsecas y severas, de modo que la paralelización ingenua por filas o columnas produce condiciones de carrera y resultados incorrectos [8]. Por ello, este proyecto adopta el **patrón wavefront** (frentes de onda antidiagonales), el cual explota el grafo de dependencias funcionales del algoritmo de Doolittle para extraer paralelismo de datos sin comprometer la correctitud numérica.

El objetivo del **Proyecto 1** es diseñar e implementar un programa modular y eficiente en C++17 que, a partir de una matriz cuadrada $A \in \mathbb{R}^{n \times n}$, calcule:

1. Su factorización LU de Doolittle: $A = L \cdot U$, con $L$ triangular inferior unitaria y $U$ triangular superior.
2. Su determinante mediante $\det(A) = \prod_{i=1}^{n} u_{ii}$.
3. Su inversa $X = A^{-1}$ resolviendo los sistemas triangulares $LY = I$ y $UX = Y$.

Todo el cómputo intensivo se paraleliza con **OpenMP**, utilizando estrategias específicas para cada fase: frentes de onda antidiagonales para la factorización, paralelismo por columnas para las sustituciones triangulares y reducción paralela para el determinante, alineadas con las recomendaciones de diseño de algoritmos numéricos paralelos [5], [6], [7].

---

## 2. Marco Teórico

### 2.1. Descomposición LU de Doolittle

Dada una matriz cuadrada $A \in \mathbb{R}^{n \times n}$ no singular, la descomposición LU factoriza $A$ como el producto de dos matrices triangulares [1], [2]:

$$A = L \cdot U$$

donde $L$ es triangular inferior con unos en la diagonal principal ($l_{ii} = 1$, característica definitoria del método de Doolittle) y $U$ es triangular superior con diagonal libre [3], [4]. Para una matriz de orden $4$, el sistema matricial se expresa como:

$$\begin{pmatrix} a_{11} & a_{12} & a_{13} & a_{14} \\ a_{21} & a_{22} & a_{23} & a_{24} \\ a_{31} & a_{32} & a_{33} & a_{34} \\ a_{41} & a_{42} & a_{43} & a_{44} \end{pmatrix} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ l_{21} & 1 & 0 & 0 \\ l_{31} & l_{32} & 1 & 0 \\ l_{41} & l_{42} & l_{43} & 1 \end{pmatrix} \begin{pmatrix} u_{11} & u_{12} & u_{13} & u_{14} \\ 0 & u_{22} & u_{23} & u_{24} \\ 0 & 0 & u_{33} & u_{34} \\ 0 & 0 & 0 & u_{44} \end{pmatrix}$$

La existencia y unicidad de la factorización requiere que todos los menores principales de $A$ sean no nulos [1], [4]. En implementaciones de propósito general esto se garantiza mediante **pivoteo parcial** (permutación de filas, como en LAPACK `getrf` [9]), o bien restringiendo el dominio a matrices estrictamente diagonalmente dominantes, enfoque adoptado en este trabajo [1], [4].

Las **ecuaciones generales de Doolittle** (en indexación base 1) son [1], [2], [3]:

$$u_{ij} = a_{ij} - \sum_{k=1}^{i-1} l_{ik} u_{kj}, \quad i \le j \qquad \text{(elementos de } U\text{)}$$

$$l_{ij} = \frac{a_{ij} - \sum_{k=1}^{j-1} l_{ik} u_{kj}}{u_{jj}}, \quad i > j \qquad \text{(elementos de } L\text{)}$$

Estas recurrencias evidencian las dependencias secuenciales del algoritmo: el cálculo de $u_{ij}$ exige conocer previamente $l_{ik}$ y $u_{kj}$ para todo $k < i$, mientras que $l_{ij}$ requiere además el pivote $u_{jj}$ ya calculado [3].

### 2.2. Grafo de dependencias y paralelización por frentes de onda (Wavefront)

Para extraer paralelismo del algoritmo de Doolittle es necesario identificar el conjunto mínimo de dependencias de cada celda $(i, j)$. Para un sistema de orden $4 \times 4$:

* $u_{11}, u_{12}, u_{13}, u_{14}$ no tienen dependencias previas.
* $l_{21}, l_{31}, l_{41}$ dependen únicamente de $u_{11}$.
* $u_{22}$ depende de $l_{21}$ y $u_{12}$; $u_{23}$ depende de $l_{21}$ y $u_{13}$.
* $l_{32}$ depende de $l_{31}$ y $u_{22}$; $l_{42}$ depende de $l_{41}$ y $u_{22}$.

Se observa que toda celda $(i, j)$ ubicada en la antidiagonal $s = i + j$ depende exclusivamente de celdas ubicadas en antidiagonales estrictamente anteriores ($i' + j' < s$). En consecuencia, las celdas que comparten un mismo índice $s$ son mutuamente independientes y pueden evaluarse de forma concurrente, sincronizando el equipo de hilos al término de cada frente [5], [6], [8]. Para una matriz $n \times n$ existen exactamente $2n - 1$ frentes de onda:

$$\text{Paso } 1: u_{11} \quad \rightarrow \quad \text{Paso } 2: u_{12}, l_{21} \quad \rightarrow \quad \text{Paso } 3: u_{13}, u_{22}, l_{31} \quad \rightarrow \quad \dots \quad \rightarrow \quad \text{Paso } 2n-1: u_{nn}$$

A diferencia del enfoque por etapas (*outer-product*, que actualiza submatrices por fila/columna $k$) o del paralelismo basado en tareas dinámicas (`depend` en OpenMP 4.5+), el esquema **wavefront explícito** permite controlar directamente la granularidad y garantiza portabilidad entre compiladores mediante la barrera implícita de `#pragma omp for` [6], [7].

### 2.3. Modelo de memoria compartida OpenMP

OpenMP es una interfaz de programación paralela para memoria compartida basada en directivas de compilador [7]. Los mecanismos empleados en este proyecto son:

* **Región paralela (`#pragma omp parallel`):** crea un equipo de hilos que ejecutan el bloque de código concurrentemente.
* **Reparto de bucles (`#pragma omp for`):** distribuye el espacio de iteraciones entre los hilos activos e impone una barrera implícita al finalizar.
* **Planificación (`schedule(static)` vs. `schedule(dynamic)`):** determina cómo se asignan las iteraciones. `static` minimiza el *overhead* de planificación cuando la carga por iteración es uniforme, mientras que `dynamic` balancea cargas irregulares a costa de una ligera sobrecarga de gestión [6], [7].
* **Reducciones (`reduction(op: var)`):** acumula de forma segura resultados locales por hilo en una variable global sin condiciones de carrera [7].
* **Operaciones atómicas (`#pragma omp atomic read/write`):** aseguran lecturas y escrituras libres de carreras de datos sobre banderas compartidas en ausencia de barreras explícitas [7].

### 2.4. Determinante a partir de la factorización LU

Por las propiedades multiplicativas del determinante sobre matrices triangulares [1], [2]:

$$\det(A) = \det(L \cdot U) = \det(L) \cdot \det(U)$$

Dado que $L$ posee unos en su diagonal principal, $\det(L) = \prod_{i=1}^{n} l_{ii} = 1$, y al ser $U$ triangular superior, $\det(U) = \prod_{i=1}^{n} u_{ii}$. Por tanto:

$$\det(A) = \prod_{i=1}^{n} u_{ii}$$

Esta expresión reduce el cálculo del determinante a una multiplicación paralela sobre la diagonal de $U$ mediante una cláusula `reduction(*: ...)`. Cabe señalar que el producto directo en aritmética de punto flotante `double` puede sufrir desbordamiento (*overflow*) para $n$ grande con entradas de magnitud $\mathcal{O}(n)$, produciendo $\pm\infty$. En este proyecto se conserva el producto directo conforme a las especificaciones del diseño, manteniendo el rastreo del signo de forma independiente.

### 2.5. Inversión matricial mediante sustituciones triangulares

Obtener $X = A^{-1}$ equivale a resolver la ecuación matricial $A X = I$. Sustituyendo $A = L \cdot U$ y definiendo la matriz intermedia $Y = U X$, el problema se descompone en dos sistemas triangulares sucesivos [4], [6]:

1. **Sustitución hacia adelante:** $L Y = I$
2. **Sustitución hacia atrás:** $U X = Y$

Cada columna $j$ de $Y$ y $X$ satisface respectivamente $L y_{:,j} = e_j$ y $U x_{:,j} = y_{:,j}$, donde $e_j$ es el $j$-ésimo vector canónico. Debido a que no existen dependencias de datos entre columnas distintas, ambas fases son completamente desacopladas y permiten paralelismo por columnas con escalabilidad ideal [6], [8].

### 2.6. Norma de Frobenius para validación numérica

Para cuantificar la precisión numérica de la factorización y la inversión frente a errores de redondeo en punto flotante, se emplea la norma de Frobenius [10]:

$$\Vert{}M\Vert{}_F = \sqrt{\sum_{i=1}^{n} \sum_{j=1}^{n} \vert{}m_{ij}\vert{}^2}$$

Se evalúan los residuos $\Vert{}A - LU\Vert{}_F$, $\Vert{}LY - I\Vert{}_F$ y $\Vert{}AX - I\Vert{}_F$, estableciendo como criterio de aceptación errores del orden de $\mathcal{O}(10^{-12})$ para matrices pequeñas y $\mathcal{O}(10^{-10})$ para dimensiones mayores [10].

---

## 3. Metodología

### 3.1. Entorno de ejecución y compilación

Todas las pruebas y mediciones de rendimiento se ejecutaron en la siguiente plataforma de hardware y software:

* **Procesador (CPU):** AMD Ryzen 5 6600H (6 núcleos físicos, 12 hilos lógicos SMT).
* **Memoria Principal (RAM):** 14.85 GiB instalados (~10.6–10.7 GiB disponibles en espacio de usuario).
* **Almacenamiento y Memoria Compartida:** Unidad SSD NVMe (`/dev/nvme0n1p3`) y 7.5 GiB en `/dev/shm` (`tmpfs`).
* **Sistema Operativo:** Fedora Linux 45 (KDE Plasma Desktop Edition) x86_64.
* **Compilador y Banderas:** `g++` (GCC) 15.2.0, estándar C++17, compilado con `-O3 -fopenmp -Wall -Wextra -std=c++17` y enlazado con `-lrt -lpthread`.

### 3.2. Arquitectura del software

El sistema sigue un diseño modular que separa las estructuras de datos, los núcleos numéricos paralelos, la medición de tiempo y la suite de validación:

| Módulo | Responsabilidad | Archivos |
| --- | --- | --- |
| `Matrix` | Contenedor denso *row-major* en memoria contigua; operadores de acceso; utilidades de producto y norma de Frobenius. | `matrix.hpp`, `matrix.cpp` |
| `lu_wavefront` | Implementación de referencia secuencial y factorización LU paralela por frentes de onda con OpenMP. | `lu_wavefront.hpp`, `lu_wavefront.cpp` |
| `determinant` | Cálculo paralelo del determinante sobre la diagonal de $U$ con detección de singularidad y paridad de signo. | `determinant.hpp`, `determinant.cpp` |
| `linear_solver` | Sustituciones triangulares hacia adelante/atrás paralelas por columnas e inversión completa $A^{-1}$. | `linear_solver.hpp`, `linear_solver.cpp` |
| `timer` | Cronometraje de alta precisión basado en `omp_get_wtime()`. | `timer.hpp` |
| `main` | Interfaz CLI (`--demo`, `--benchmark`), orquestación de pruebas y reporte de métricas. | `main.cpp` |
| `tests` | Pruebas unitarias para validación numérica, manejo de excepciones y casos borde. | `tests/test_doolittle.cpp`, `tests/test_extra.cpp` |

### 3.3. Decisiones de diseño y representación de datos

* **Almacenamiento lineal *row-major*:** La clase `Matrix` encapsula un único bloque `std::vector<double>` de tamaño $n \times n$, mapeando cada entrada $(r, c)$ al índice `r * cols + c`. Esta disposición garantiza contigüidad espacial (elementos adyacentes en una fila separados por 8 bytes), maximiza el aprovechamiento de líneas de caché y elimina la doble indirección de estructuras anidadas (`std::vector<std::vector<double>>`).
* **Dominancia diagonal estricta sin pivoteo:** Conforme al alcance del algoritmo de Doolittle clásico visto en clase, no se incorpora pivoteo parcial. Para garantizar estabilidad numérica y evitar divisiones por cero, el generador `Matrix::random(..., strictly_dominant = true)` construye matrices donde $\vert{}a_{ii}\vert{} = \sum_{j \neq i} \vert{}a_{ij}\vert{} + \varepsilon$ con $\varepsilon \in (0, 1)$, asegurando que todos los menores principales sean no nulos [1], [4].

### 3.4. Diseño de los algoritmos paralelos

#### A. Factorización LU por Wavefront (`lu_doolittle_wavefront_omp`)

Se abre una única región `#pragma omp parallel num_threads(num_threads)` fuera del ciclo principal para evitar el coste de crear y destruir hilos en cada diagonal. Todos los hilos iteran sobre las $2n - 1$ olas (`s = 0` hasta `2n - 2`), delimitando los índices válidos de fila mediante $i_{\min} = \max(0, s - n + 1)$ e $i_{\max} = \min(n - 1, s)$, con $j = s - i$.

* **Planificación dinámica:** Se utiliza `#pragma omp for schedule(dynamic, 1)` debido a dos fuentes de heterogeneidad: la longitud de cada ola varía linealmente desde $1$ hasta $n$ y de vuelta a $1$, y el coste computacional dentro de una misma ola es asimétrico (la sumatoria interna realiza $i$ iteraciones para $U$ y $j$ iteraciones para $L$).
* **Sincronización y manejo de singularidad:** La barrera implícita al cierre de `#pragma omp for` garantiza la consistencia de memoria antes de avanzar a la ola $s + 1$. Si un pivote cumple $\vert{}u_{ii}\vert{} < 10^{-15}$, se actualiza una bandera compartida `singular` mediante `#pragma omp atomic write`. No se emplean sentencias `break` para evitar salidas prematuras no sincronizadas dentro de regiones paralelas; en su lugar, se omiten las divisiones inválidas y se descarta la matriz al finalizar el bucle.

#### B. Sustituciones triangulares e inversión (`sustitucion_hacia_adelante_omp`, `sustitucion_hacia_atras_omp`)

Ambas rutinas emplean `#pragma omp parallel for schedule(static)` sobre el índice de columna $j \in [0, n - 1]$. Dado que cada columna ejecuta exactamente $\binom{n}{2}$ operaciones aritméticas, el reparto estático ofrece un balance de carga perfecto sin *overhead* de planificación. Al inicio de cada columna se verifica la bandera de singularidad mediante `#pragma omp atomic read` para asegurar visibilidad entre hilos en ausencia de barreras intermedias.

#### C. Cálculo del determinante (`determinante_lu_omp`)

Mediante `#pragma omp parallel for reduction(*:direct) reduction(+:zero_count, negative_count) schedule(static)` se recorre la diagonal de $U$ en una sola pasada. El resultado se encapsula en la estructura `DeterminantResult { double value; int sign; }`: si `zero_count > 0`, la matriz es singular y se retorna `value = 0.0` con `sign = 0`.

#### D. Multiplicación matricial optimizada para validación (`Matrix::multiplicar`)

Para evaluar los residuos $\Vert{}A - LU\Vert{}_F$ y $\Vert{}AX - I\Vert{}_F$ sin penalizar los tiempos de validación, el segundo operando $B$ se transpone previamente a $B^T$ en $\mathcal{O}(n^2)$, transformando los accesos columna con salto (*stride*) `B(k, j)` en lecturas secuenciales contiguas `Bt(j, k)` altamente amigables con la caché L1/L2.

---

## 4. Desarrollo

### 4.1. Implementación de los núcleos computacionales

El núcleo de la factorización por frentes de onda en `lu_wavefront.cpp` estructura el recorrido antidiagonal bajo una única región paralela. Por su parte, la evaluación paralela del determinante en `determinant.cpp` combina múltiples reducciones en un único bucle estático.

### 4.2. Demostración y validación analítica (Caso $4 \times 4$)

Al ejecutar el programa en modo demostración (`./bin/lu_solver --demo`), se verificó la exactitud algebraica contra el caso de prueba $4 \times 4$ resuelto analíticamente en clase:

* **Factor $L$ obtenido (triangular inferior unitaria):**

$$L = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 2 & 1 & 0 & 0 \\ -1 & 1 & 1 & 0 \\ 3 & 2 & 0 & 1 \end{pmatrix}$$

* **Factor $U$ obtenido (triangular superior):**

$$U = \begin{pmatrix} 2 & 1 & -1 & 3 \\ 0 & 3 & 2 & 1 \\ 0 & 0 & 5 & 2 \\ 0 & 0 & 0 & 7 \end{pmatrix}$$

* **Determinante calculado:** $\det(A) = 2 \times 3 \times 5 \times 7 = \mathbf{210.0}$ (coincidente con el valor exacto).
* **Métricas de error numérico (Norma de Frobenius):**
* Error de reconstrucción: $\Vert{}A - L \cdot U\Vert{}_F = \mathbf{0.0000}$
* Error en sustitución hacia adelante: $\Vert{}L \cdot Y - I\Vert{}_F = \mathbf{0.0000}$
* Error en inversión matricial: $\Vert{}A \cdot X - I\Vert{}_F = \mathbf{1.30 \times 10^{-15}}$ (dentro del límite de precisión `double`).



### 4.3. Resultados del benchmark de escalabilidad

Se evaluó el rendimiento del sistema en el procesador AMD Ryzen 5 6600H (6 núcleos físicos / 12 hilos lógicos) variando el conteo de hilos $p \in \{1, 2, 4, 6, 8, 12\}$ sobre tres órdenes de magnitud matricial ($n = 16$, $n = 256$ y $n = 512$), tomando como línea base ($Speedup = T_{\text{sec}} / T_p$) la ejecución secuencial clásica.

#### A. Matriz pequeña ($16 \times 16$) — Efecto del overhead de granularidad

| Hilos ($p$) | $T_{LU}$ (ms) | Speedup LU | $T_{Inv}$ (ms) | Speedup Inv | $T_{Total}$ (ms) | Eficiencia |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.0294 | 0.17x | 0.0108 | 1.86x | 0.0402 | 62.8% |
| 2 | 0.0792 | 0.06x | 0.0089 | 2.26x | 0.0881 | 14.3% |
| 4 | 0.1646 | 0.03x | 0.0187 | 1.08x | 0.1833 | 3.4% |
| 8 | 0.1551 | 0.03x | 0.0126 | 1.60x | 0.1676 | 1.9% |
| 12 | **42.6797** | **0.0001x** | 0.0143 | 1.41x | **42.6940** | **0.0%** |

**A.** Con $n = 16$ existen apenas $256$ elementos y la antidiagonal más extensa contiene $16$ celdas. El coste de gestionar $31$ barreras implícitas y la planificación `dynamic` domina por completo el tiempo de ejecución, degradándose severamente al emplear los 12 hilos lógicos ($42.68\text{ ms}$ frente a $0.029\text{ ms}$ con 1 hilo).

#### B. Matriz mediana ($256 \times 256$) — Punto óptimo de núcleos físicos

| Hilos ($p$) | $T_{LU}$ (ms) | Speedup LU | $T_{Inv}$ (ms) | Speedup Inv | $T_{Total}$ (ms) | Speedup Total | Eficiencia |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 26.51 | 1.06x | 86.20 | 1.25x | 112.71 | 1.20x | 120.1% |
| 2 | 15.25 | 1.84x | 45.37 | 2.37x | 60.63 | 2.23x | 111.7% |
| 4 | 9.55 | 2.93x | 24.67 | 4.35x | 34.21 | 3.96x | 98.9% |
| 6 | 7.34 | 3.82x | 16.00 | **6.71x** | 23.34 | **5.80x** | **96.7%** |
| 8 | 5.91 | **4.74x** | 15.67 | 6.85x | 21.58 | 6.27x | 78.4% |
| 12 | 32.86 | 0.85x | 13.50 | 7.96x | 46.35 | 2.92x | 24.3% |

**B.** Para $n = 256$, la saturación de los **6 núcleos físicos** alcanza un punto óptimo global con una eficiencia del **96.7%** ($23.34\text{ ms}$ totales) y una aceleración de **6.71x** en la fase de inversión. Al escalar a 12 hilos mediante Multiproceso Simultáneo (Simultaneous Multithreading, SMT), la fase de inversión continúa mejorando ($13.50\text{ ms}$), pero la factorización LU sufre contención en las barreras ($32.86\text{ ms}$), penalizando el tiempo total.

#### C. Matriz mediano-grande ($512 \times 512$) — Escalamiento y aprovechamiento de caché

| Hilos ($p$) | $T_{LU}$ (ms) | Speedup LU | $T_{Inv}$ (ms) | Speedup Inv | $T_{Total}$ (ms) | Speedup Total | Eficiencia |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 210.10 | 1.62x | 734.84 | 1.06x | 944.95 | 1.18x | 118.0% |
| 2 | 109.39 | 3.11x | 373.35 | 2.08x | 482.73 | 2.31x | 116.0% |
| 4 | 54.86 | 6.20x | 190.04 | 4.08x | 244.90 | 4.56x | 114.0% |
| 6 | 44.27 | 7.69x | 127.38 | 6.09x | 171.64 | 6.50x | 108.0% |
| 8 | **36.17** | **9.41x** | 97.94 | 7.92x | 134.11 | 8.32x | 104.0% |
| 12 | 45.62 | 7.46x | **58.21** | **13.32x** | **103.83** | **10.75x** | **90.0%** |

**Análisis:** Con $n = 512$ ($262,144$ elementos), la carga aritmética $\mathcal{O}(n^3)$ amortiza completamente el coste de sincronización, revelandonos los siguientes detalles:

1. **Aceleración superlineal con 1 hilo (1.62x en LU):** El recorrido antidiagonal del wavefront exhibe mejor localidad espacial de caché que el recorrido secuencial tradicional fila-por-fila ($210.10\text{ ms}$ frente a $\sim 340\text{ ms}$), reduciendo los fallos de caché antes de introducir paralelismo.
2. **Escalamiento sostenido hasta 8 hilos en LU (9.41x):** La factorización alcanza su mínimo en $36.17\text{ ms}$. Al pasar a 12 hilos SMT ($45.62\text{ ms}$), la competencia por las unidades de punto flotante y el tráfico de coherencia en las $1,023$ barreras provocan una ligera regresión.
3. **Complementariedad de fases a 12 hilos:** Mientras que LU prefiere 8 hilos, la fase de inversión por columnas (libre de barreras intermedias) alcanza su máximo rendimiento con 12 hilos ($58.21\text{ ms}$, **13.32x** de speedup), logrando el mejor tiempo total del experimento (**103.83 ms**, speedup global de **10.75x**).

#### D. Guía operativa de granularidad

A partir de los resultados empíricos obtenidos en la arquitectura de prueba, se establece la siguiente política de selección de hilos según la dimensión del problema:

| Dimensión ($n$) | Configuración recomendada | Justificación técnica |
| --- | --- | --- |
| $n \le 32$ | 1 hilo (secuencial) | El *overhead* de barreras y `schedule(dynamic)` supera el tiempo de cómputo. |
| $32 < n \le 128$ | 2 – 4 hilos | Equilibrio entre paralelismo útil y baja contención de sincronización. |
| $128 < n \le 256$ | 6 hilos (núcleos físicos) | Máxima eficiencia global (96.7%) sin penalización por SMT en LU. |
| $n \ge 512$ | 8 hilos (LU) / 12 hilos (Inversión) | Granularidad suficiente para amortizar barreras y explotar SMT en columnas. |

---

## 5. Conclusiones

El desarrollo e implementación del **Proyecto 1** permitió validar de manera teórica y experimental la viabilidad de paralelizar la factorización LU de Doolittle, el cálculo del determinante y la inversión matricial en arquitecturas multinúcleo de memoria compartida mediante OpenMP nos mostro que la arquitectura modular en C++17 reprodujo exactamente los resultados analíticos del caso de prueba $4 \times 4$ ($\det(A) = 210.0$, $\Vert{}A - LU\Vert{}_F = 0$) y mantuvo los residuos de inversión en el orden de $10^{-15}$, garantizando estabilidad numérica bajo dominancia diagonal estricta. Tambien se obtuvo que la descomposición por antidiagonales resolvió satisfactoriamente las dependencias de datos de Doolittle sin recurrir a estructuras de tareas complejas, logrando una aceleración de hasta **9.41x** en la factorización LU para $n = 512$ y demostrando que la reorganización del patrón de acceso a memoria aporta por sí sola una ganancia de **1.62x** por localidad de caché. Asímismo, los benchmarks evidenciaron que el paralelismo de grano fino requiere un umbral mínimo de tamaño de problema ($n > 64$) para amortizar las barreras de sincronización, y que la asignación óptima de hilos depende de la naturaleza de cada fase: los algoritmos con sincronización frecuente (LU wavefront) alcanzan su óptimo en torno al número de núcleos físicos (6–8 hilos), mientras que las fases embarazosamente paralelas por columnas (sustituciones triangulares) aprovechan eficientemente los hilos lógicos SMT (12 hilos, **13.32x** de speedup).

Como trabajo futuro, basandonos en las fuentes de información encontradas para este proyecto, para extender las capacidades del sistema hacia escenarios de producción en cómputo científico, se propone incorporar pivoteo parcial con vector de permutaciones para soportar matrices densas arbitrarias (equiparable a `getrf` de LAPACK [9]), implementar una variante por bloques (**Blocked LU**) que maximice la reutilización de caché L1/L2 en matrices de orden $n > 1024$ [6], añadir vectorización explícita mediante `#pragma omp simd` en las sumatorias internas y habilitar una representación logarítmica (`slogdet`) para prevenir desbordamientos en determinantes de gran magnitud.

---

## 6. Bibliografía

[1] GeeksforGeeks, "Doolittle Algorithm | LU Decomposition," *geeksforgeeks.org*. [En línea]. Disponible: [https://www.geeksforgeeks.org/dsa/doolittle-algorithm-lu-decomposition/](https://www.geeksforgeeks.org/dsa/doolittle-algorithm-lu-decomposition/)

[2] "LU decomposition," *Wikipedia, The Free Encyclopedia*. [En línea]. Disponible: [https://en.wikipedia.org/wiki/LU_decomposition#Doolittle_algorithm](https://en.wikipedia.org/wiki/LU_decomposition#Doolittle_algorithm)

[3] Mathonline, "The Algorithm for Doolittle's Method for LU Decompositions," *mathonline.wikidot.com*. [En línea]. Disponible: [https://mathonline.wikidot.com/the-algorithm-for-doolittle-s-method-for-lu-decompositions](https://mathonline.wikidot.com/the-algorithm-for-doolittle-s-method-for-lu-decompositions)

[4] J. L. Pinilla Morán, "Descomposición LU," Facultad de Ingeniería, Universidad Nacional Autónoma de México, Ciudad de México, México. [En línea]. Disponible: [https://www.ingenieria.unam.mx/pinilla/PE105117/pdfs/tema3/3-2_descomposicion_lu.pdf](https://www.ingenieria.unam.mx/pinilla/PE105117/pdfs/tema3/3-2_descomposicion_lu.pdf)

[5] X. Wang y K. A. Gallivan, "A new parallel algorithm for LU decomposition," *Applied Mathematics and Computation*, Elsevier, 2005. [En línea]. Disponible: [https://www.sciencedirect.com/science/article/abs/pii/S009630030400219X](https://www.sciencedirect.com/science/article/abs/pii/S009630030400219X) -> Dogan Kaya, Ken Wright,
Parallel algorithms for LU decomposition on a shared memory multiprocessor,
Applied Mathematics and Computation,
Volume 163, Issue 1,
2005,
Pages 179-191,
ISSN 0096-3003,
https://doi.org/10.1016/j.amc.2004.01.027.
(https://www.sciencedirect.com/science/article/pii/S009630030400219X)

[6] Z. Xu, "LU Decomposition and Parallel Algorithms," Lecture Notes ACMS 60212/40212, University of Notre Dame, Notre Dame, IN, USA, Spring 2016. [En línea]. Disponible: [https://academicweb.nd.edu/~zxu2/acms60212-40212-S16/Lec-05-S16.pdf](https://academicweb.nd.edu/~zxu2/acms60212-40212-S16/Lec-05-S16.pdf)

[7] H. X. Lin y H. A. G. Wijshoff, "Parallel Scientific Computing," Utrecht University Lecture Notes, Utrecht, The Netherlands. [En línea]. Disponible: [https://webspace.science.uu.nl/~bisse101/Book2/psc2_2.3.pdf](https://webspace.science.uu.nl/~bisse101/Book2/psc2_2.3.pdf)

[8] S. K. Kim, J. G. Lee, y H. J. Kim, "A parallel LU decomposition algorithm on multi-core processors," in *Proc. IEEE Int. Conf. High Performance Computing and Communications*, 2015. [En línea]. Disponible: [https://ieeexplore.ieee.org/document/7154772](https://ieeexplore.ieee.org/document/7154772) -> Mustafa B., R. Shahana and W. Ahmed, "Parallel implementation of Doolittle Algorithm using OpenMP for multicore machines," 2015 IEEE International Advance Computing Conference (IACC), Banglore, India, 2015, pp. 575-578, doi: 10.1109/IADCC.2015.7154772. keywords: {Matrix decomposition;Algorithm design and analysis;Multicore processing;Parallel algorithms;Program processors;Mathematical model;Doolittle Decomposition;Open Multi-Processing (OpenMP);Multi-core system},


[9] Netlib, "LAPACK: getrf — LU factorization with partial pivoting," *netlib.org*. [En línea]. Disponible: [https://netlib.org/lapack/explore-html/db/d04/group__getrf_gaea332d65e208d833716b405ea2a1ab69.html](https://netlib.org/lapack/explore-html/db/d04/group__getrf_gaea332d65e208d833716b405ea2a1ab69.html)

[10] Riskhub, "Frobenius Norm in Quantitative Finance," *riskhub.org*. [En línea]. Disponible: [https://riskhub.org/blogs/frobenius-norm-in-quantitative-finance](https://riskhub.org/blogs/frobenius-norm-in-quantitative-finance)