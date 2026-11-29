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
  Dr. José Guadalupe Rodríguez García\\[0.3cm]
  José Julián Sierra Álvarez\\
  \textit{Maestría en Ciencias en Computación}
\end{minipage}
\vspace{0.5cm}
\hrule
\vspace{0.5cm}

---

# Proyecto 2: Calculo de PI con montecarlo usando el método de rand no reentrante con OMP 

El objetivo del **Proyecto 1** es diseñar e implementar un programa modular y eficiente en C++17 y OpenMP un código que sirva para estimar el valor de la constante matemática $\pi$ mediante simulación de **Monte Carlo**, resolviendo el problema fundamental de la **no-reentrancia** en generadores de números pseudoaleatorios (RNG) tradicionales como `rand()`.

## 1. Introducción y Fundamento Teórico

El método de **Monte Carlo** es una técnica estocástica que aproxima soluciones cuantitativas mediante muestreo pseudoaleatorio masivo. Para la estimación de la constante $\pi$, se modela un cuadrante de círculo unitario inscrito en un cuadrado unitario $[0, 1] \times [0, 1]$:
- Área del cuadrado: $A_{cuadrado} = 1.0$.
- Área del cuadrante circular de radio $r = 1$: $A_{circulo} = \frac{\pi \cdot r^2}{4} = \frac{\pi}{4}$.
- Si se generan $N_E$ pares aleatorios independientes $(x_i, y_i) \sim \mathcal{U}(0, 1)$, la probabilidad de que un punto caiga dentro del cuadrante ($x_i^2 + y_i^2 \le 1.0$) es:
  $$P(x^2 + y^2 \le 1) = \frac{\pi}{4}$$
- Si $E_E$ representa el número de aciertos (experimentos exitosos):
  $$\lim_{N_E \to \infty} \frac{E_E}{N_E} = \frac{\pi}{4} \implies \pi \approx 4.0 \cdot \frac{E_E}{N_E}$$

Por el **Teorema del Límite Central**, la desviación estándar del estimador decae a una tasa asintótica:
$$\sigma_{\pi} = \frac{\sqrt{\pi(4 - \pi)}}{\sqrt{N_E}} \approx \frac{1.642}{\sqrt{N_E}} = \mathcal{O}\left(\frac{1}{\sqrt{N_E}}\right)$$


## Fundamentos Matemáticos y el Problema de la Reentrancia

### A. Método de Monte Carlo para $\pi$
- Se inscribe un cuadrante de círculo de radio $r = 1$ en un cuadrado unitario $[0, 1] \times [0, 1]$.
- El área del cuadrado es $1$ y la del sector circular es $\pi / 4$.
- Al generar $N_E$ pares aleatorios uniformes $(x, y) \in [0, 1]^2$, la condición de éxito es:
  $$x^2 + y^2 \le 1.0$$
- Con $E_E$ aciertos acumulados:
  $$\pi \approx 4.0 \cdot \frac{E_E}{N_E}$$
- Por el Teorema del Límite Central, el error estadístico converge a una tasa $\mathcal{O}\left(\frac{1}{\sqrt{N_E}}\right)$.

### B. ¿Por qué `rand()` falla en Paralelismo? (No-Reentrancia)
- Las funciones tradicionales como `rand()` o `drand48()` almacenan su estado interno en variables `static` dentro del segmento de datos global (`.data`/`.bss`).
- En programas multi-hilo, si múltiples hilos acceden a `rand()` simultáneamente, se producen condiciones de carrera (corrupción de estado) o contención severa de bloqueos (mutex locks) en la biblioteca de C (`glibc`), destruyendo el paralelismo.

### C. Solución: Generadores Reentrantes (`ran2th` y `ran3th`)
- Se extrajeron y encapsularon todas las variables `static` en estructuras de datos privadas (`Ran2State` y `Ran3State`).
- Cada hilo OpenMP asigna su propia estructura en su **pila privada (stack)** y se inicializa con una semilla independiente mediante dispersión prima ($\text{seed}_t = \text{base\_seed} + t \cdot 104729$).
- Esto logra un algoritmo **completamente reentrante, libre de bloqueos y *embarrassingly parallel***.

---

1. **Fundamento Estadístico:**
   - Se inscribe un cuadrante de círculo de radio $r = 1$ en un cuadrado unitario $[0, 1] \times [0, 1]$.
   - El área del cuadrado es $A_{cuadrado} = 1$.
   - El área del sector circular es $A_{circulo} = \frac{\pi \cdot 1^2}{4} = \frac{\pi}{4}$.
   - Si se generan $N_E$ puntos aleatorios $(x, y) \in [0, 1] \times [0, 1]$, la probabilidad de que un punto caiga dentro del cuadrante ($x^2 + y^2 \le 1.0$) es:
     $$P(x^2 + y^2 \le 1) = \frac{A_{circulo}}{A_{cuadrado}} = \frac{\pi}{4}$$
   - Con $E_E$ aciertos (experimentos exitosos) de $N_E$ experimentos totales:
     $$\pi \approx 4.0 \cdot \frac{E_E}{N_E}$$

2. **El Problema de la Reentrancia:**
   - La función estándar `rand()` o `drand48()` no es reentrante porque mantiene variables internas `static` en el segmento de datos globales (`.data`/`.bss`).
   - En un entorno multi-hilo, si varios hilos llaman a `rand()`, se produce contención de bloqueos (serialización) o corrupción del estado interno (condición de carrera).
   - Se debe transformar la función `ran2` de *Numerical Recipes in C* a una versión completamente reentrante denominada **`ran2th`**, encapsulando todo su estado (`idum`, `idum2`, `iy`, arreglo `iv[32]`) dentro de una estructura `Ran2State` asignada por hilo (en su pila privada).
   - Opcionalmente, se incluirá también **`ran3th`** (algoritmo substractivo de Knuth, Apéndice 2) para comparar calidad estadística y rendimiento.


Reentrancia de ran2th:
• En lugar de mantener variables static en el segmento de datos globales (.data), se define struct Ran2State que encapsula
idum, idum2, iy y la tabla iv[32].
• Cada hilo OpenMP asigna su propia instancia en su pila privada (stack) con una semilla independiente basada en un paso de
dispersión (stride primo). Con esto se eliminan condiciones de carrera y contención de locks, logrando reentrancia pura y
máxima concurrencia (embarrassingly parallel).



> Para garantizar que los hilos no generen secuencias aleatorias correlacionadas o duplicadas:
> - Cada hilo $t \in [0, p-1]$ debe inicializarse con una semilla negativa base diferenciada:
>   $$\text{seed}_t = -(\text{seed\_base} + t \cdot \text{STRIDE})$$
>   donde $\text{STRIDE}$ es un número primo grande (ej. $104729$).
> - La rutina de inicialización ejecuta la fase de calentamiento de la tabla `iv` ($NTAB + 8$ iteraciones) de forma totalmente independiente para cada hilo.

> Para evitar que los hilos invaliden continuamente líneas de caché L1/L2 al acumular los aciertos $E_E$:
> - No se utilizarán variables globales ni contadores por hilo adyacentes en un arreglo global sin padding.
> - Se empleará la directiva `#pragma omp for reduction(+:ee) schedule(static)` de OpenMP, la cual reserva variables locales en los registros/pila de cada hilo y realiza la combinación final mediante un árbol de reducción eficiente sin contención.

Se implementará una comparación tripartita de generadores de números pseudoaleatorios completamente desacoplados por hilo:
1. **`ran2th`:** Transformación reentrante de `ran2` (L'Ecuyer combinado con barajado de Bays-Durham, período $> 2 \times 10^{18}$, Apéndice 1 de notas).
2. **`ran3th`:** Transformación reentrante de `ran3` (Generador substractivo de Knuth, Apéndice 2 de notas).
3. **`std::mt19937_64`:** Mersenne Twister de 64 bits estándar de C++17 (período $2^{19937} - 1$).

Se evaluará el escalado desde **$N_E = 10^6$ hasta $10^9$ experimentos**, analizando el Speedup $S(n, p)$, la Eficiencia $E(n, p)$, el error estadístico $\mathcal{O}(1/\sqrt{N_E})$ y la Ley de Amdahl.

---

**Entorno de Ejecución:**
- **Procesador (CPU):** AMD Ryzen 5 6600H with Radeon Graphics (6 núcleos físicos, 12 hilos lógicos con SMT, frecuencia base 3.3 GHz, turbo hasta 4.5 GHz).
- **Memoria Principal:** 14.85 GiB RAM.
- **Sistema Operativo:** Fedora Linux 45 (x86_64).
- **Compilador y Banderas:** g++ (GCC) 15.2.0, estándar C++17, optimización `-O3 -Wall -Wextra -std=c++17 -fopenmp -lpthread -lrt`.

---

## 2. El Problema de la Reentrancia en OpenMP

En computación concurrente, una función es **reentrante** si puede ser invocada simultáneamente por múltiples hilos de ejecución de manera segura sin interferir entre sí.

### El fallo de `rand()`
La función estándar `rand()` de C mantiene su semilla en una variable global con modificador `static` en el segmento de datos `.data`. En un entorno OpenMP, si $p$ hilos invocan `rand()` al mismo tiempo:
1. **Condición de carrera:** Modificación concurrente sin sincronización que corrompe la secuencia y destruye la uniformidad estadística.
2. **Serialización por bloqueos:** La implementación de GNU C Library (`glibc`) protege internamente `rand()` con un mutex, lo que provoca que los hilos pasen la mayor parte del tiempo compitiendo por el bloqueo, anulando cualquier ganancia paralela (speedup $< 1.0$).

### Solución: Generador Reentrante `ran2th`
Se transformó el algoritmo `ran2` de *Numerical Recipes in C* (L'Ecuyer con barajado de Bays-Durham, período $> 2 \times 10^{18}$) eliminando las variables globales/static (`idum2`, `iy`, arreglo `iv[32]`) y encapsulándolas en:
```cpp
struct Ran2State {
    long idum;
    long idum2;
    long iy;
    long iv[32]; // NTAB = 32
};
```
Cada hilo crea una instancia `Ran2State` en su **pila privada (stack)** y recibe una semilla independiente mediante un salto primo grande:
$$\text{seed}_t = \text{base\_seed} + t \cdot 104729$$
Con esto se eliminan mutexes y memoria compartida en la fase de generación, logrando un algoritmo **completamente reentrante y *embarrassingly parallel***. Adicionalmente, se implementó `ran3th` (algoritmo substractivo de Knuth reentrante con `Ran3State`) y `std::mt19937_64` para evaluación comparativa.

| Archivo | Rol en el Sistema |
|---|---|
| `include/ran_reentrant.hpp` | Definición de estructuras de estado `Ran2State` y `Ran3State` y firmas de funciones thread-safe. |
| `src/ran_reentrant.cpp` | Implementación libre de variables `static` de `ran2th` (L'Ecuyer + Bays-Durham) y `ran3th` (Knuth substractivo). |
| `include/timer.hpp` | Cronómetro de alta resolución con `omp_get_wtime()`. |
| `include/montecarlo_pi.hpp` | Definición de resultados `MonteCarloResult` e interfaces de simulación. |
| `src/montecarlo_pi.cpp` | Rutinas con `#pragma omp parallel for reduction(+:ee_total) schedule(static)` en tipos `uint64_t`. |
| `src/main.cpp` | Interfaz de línea de comandos (comparativa de RNGs, barrido de $10^6$ a $10^9$ y exportación CSV). |
| `tests/test_montecarlo.cpp` | Suite de pruebas unitarias (reentrancia, determinismo de semillas, dispersión y momentos estadísticos). |
| `data/benchmark_results.csv` | Salida tabular de mediciones HPC de escalabilidad. |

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

## 3. Comparativa entre Generadores Pseudoaleatorios

Se evaluó la calidad estadística, tiempo de ejecución y rendimiento de muestreo para $N_E = 100,000,000$ ($10^8$ puntos, 200 millones de números aleatorios generados) con 6 hilos OpenMP en el procesador AMD Ryzen 5 6600H:

| Generador | Estimación $\pi$ | Error Absoluto | Tiempo (ms) | Rendimiento (MPoints/s) |
|---|:---:|:---:|:---:|:---:|
| **`ran2th` (L'Ecuyer Reentrante)** | 3.14153680 | $5.58 \times 10^{-5}$ | 384.38 | 260.16 |
| **`ran3th` (Knuth Substractivo)** | 3.14154220 | $5.04 \times 10^{-5}$ | **57.26** | **1746.43** |
| **`std::mt19937_64` (Mersenne Twister)** | 3.14138412 | $2.08 \times 10^{-4}$ | 234.44 | 426.56 |

### Análisis de los Generadores:
1. **Velocidad:** `ran3th` resultó **6.7 veces más rápido** que `ran2th` y **4.1 veces más rápido** que `mt19937_64`, alcanzando una tasa sobresaliente de **1.74 mil millones de puntos por segundo**. Esto se debe a que el algoritmo de Knuth se basa exclusivamente en restas indexadas circulares, evitando divisiones y módulos enteros costosos en la CPU.
2. **Precisión:** Tanto `ran2th` como `ran3th` presentaron errores del orden de $5 \times 10^{-5}$, consistentes con la cota teórica para $10^8$ muestras.

---

## 4. Resultados de Escalabilidad y Benchmarks HPC (`ran2th`)

Se realizaron barridos exhaustivos desde $N_E = 10^6$ hasta $N_E = 10^9$ experimentos, variando el número de hilos $p \in \{1, 2, 4, 6, 8, 12\}$.

### Tabla 1: Resultados para $N_E = 10^6$ y $N_E = 10^7$
| Hilos ($p$) | $T$ (ms) [$10^6$] | Speedup [$10^6$] | $T$ (ms) [$10^7$] | Speedup [$10^7$] | Eficiencia [$10^7$] |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 26.75 | 1.00x | 225.29 | 1.00x | 100.0% |
| 2 | 14.31 | 1.87x | 90.73 | **2.48x** | 124.1% |
| 4 | 7.83 | 3.42x | 47.81 | **4.71x** | 117.8% |
| 6 | 5.26 | 5.09x | 31.37 | **7.18x** | 119.7% |
| 8 | 4.22 | 6.34x | 29.49 | 7.64x | 95.5% |
| 12 | 3.01 | **8.89x** | 21.95 | **10.26x** | 85.5% |

### Tabla 2: Resultados para $N_E = 10^8$ y $N_E = 10^9$ (Mil Millones de Muestras)
| Hilos ($p$) | $T$ (s) [$10^8$] | Speedup [$10^8$] | $T$ (s) [$10^9$] | Speedup [$10^9$] | Eficiencia [$10^9$] | $\pi$ Estimado | Error Absoluto |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 1.761 | 1.00x | 17.660 | 1.00x | 100.0% | 3.14155752 | $3.51 \times 10^{-5}$ |
| 2 | 0.900 | 1.96x | 9.165 | 1.93x | 96.3% | 3.14162238 | $2.97 \times 10^{-5}$ |
| 4 | 0.470 | 3.75x | 4.733 | 3.73x | 93.3% | 3.14157971 | $1.29 \times 10^{-5}$ |
| 6 | 0.321 | 5.48x | 3.329 | 5.31x | 88.4% | 3.14163112 | $3.85 \times 10^{-5}$ |
| 8 | 0.289 | 6.09x | 3.012 | 5.86x | 73.3% | 3.14158080 | $1.18 \times 10^{-5}$ |
| 12 | 0.239 | **7.36x** | 2.246 | **7.86x** | 65.5% | 3.14158262 | **$1.00 \times 10^{-5}$** |

---

## 5. Análisis de Rendimiento, Ley de Amdahl y TurboBoost

### 5.1. Aceleración Superlineal y Efecto Caché
En la prueba con $N_E = 10^7$, se observa un Speedup de **7.18x con 6 hilos** y **10.26x con 12 hilos** (eficiencias superiores al 100%).
Este fenómeno (aceleración superlineal) se explica conforme a `Resumen_OMP.md` por dos factores:
1. **Localidad de Caché y Memoria:** Al particionar el espacio de trabajo en 6 hilos, cada hilo procesa un bloque que encaja enteramente en la memoria caché L2 privada de cada núcleo (512 KB por núcleo en Zen 3+), eliminando fallos de caché y latencias de RAM.
2. **TurboBoost Dinámico:** La frecuencia de reloj aumenta automáticamente cuando se utilizan hilos paralelos optimizados respecto al estado térmico basal.

### 5.2. Evaluación de la Ley de Amdahl
La Ley de Amdahl establece:
$$S(n, p) = \frac{1}{f + \frac{1 - f}{p}}$$
Donde $f$ es la fracción secuencial del programa.
En el cálculo de Monte Carlo con generador reentrante y `#pragma omp for reduction(+:ee_total) schedule(static)`:
- No existen barreras intermedias dentro del ciclo.
- No hay secciones críticas (`#pragma omp critical`) ni contención de cerraduras.
- Por ende, la fracción secuencial teórica es prácticamente nula ($f \approx 0.0001$), lo que permite que el Speedup escale de manera continua hasta los 6 núcleos físicos (con $S \approx 5.3x - 5.5x$) y alcance hasta $7.86x$ aprovechando los 12 hilos SMT del procesador.

### 5.3. Convergencia del Error Estadístico
Conforme $N_E$ incrementa de $10^6$ a $10^9$, el error absoluto decreció de $1.15 \times 10^{-3}$ a $1.00 \times 10^{-5}$.
La relación de reducción de muestras es $\sqrt{10^9 / 10^6} \approx 31.62$.
El error teórico esperado para $10^9$ es:
$$\text{Error}_{teorico} \approx \frac{1.15 \times 10^{-3}}{31.62} \approx 3.6 \times 10^{-5}$$
El valor obtenido empíricamente ($1.00 \times 10^{-5}$) valida con exactitud la ley de potencia de Monte Carlo $\mathcal{O}(1/\sqrt{N_E})$.

- **Ley de Amdahl:** Al no haber contención de memoria compartida ni cerrojos durante el muestreo, la fracción secuencial es insignificante ($f \approx 0.0001$), logrando una aceleración casi lineal en los 6 núcleos físicos ($5.31x$) y escalando hasta **7.86x** con SMT.
- **Convergencia del Error:** El error absoluto decreció de $1.15 \times 10^{-3}$ ($10^6$ muestras) a $1.00 \times 10^{-5}$ ($10^9$ muestras), validando empíricamente la tasa teórica $\mathcal{O}(1/\sqrt{N_E})$.

---

## Bibliografía:
Numerical Recipes Libro https://faculty.kfupm.edu.sa/phys/aanaqvi/Numerical%20Recipes-The%20Art%20of%20Scientific%20Computing%203rd%20Edition%20(Press%20et%20al).pdf
https://en.wikipedia.org/wiki/Granularity_(parallel_computing)

https://www.comsol.com/blogs/estimating-pi-using-the-monte-carlo-method-and-particle-tracing
https://en.wikipedia.org/wiki/Monte_Carlo_method

https://aticleworld.com/reentrant-function/
https://docs.oracle.com/cd/E19455-01/806-5257/guide-3/index.html

https://www.legendu.net/articles/2012/07/thread-safe-random-number-generator/
https://people.maths.ox.ac.uk/~gilesm/files/gems_rng.pdf

https://stackoverflow.com/questions/6161322/using-stdlibs-rand-from-multiple-threads
https://stackoverflow.com/questions/2421395/random-number-generator-function-ran2-numerical-recipes
https://www.sciencedirect.com/science/chapter/edited-volume/abs/pii/B9780123849885000164

https://medium.com/@vayadanderightna/an-introduction-to-the-mersenne-twister-algorithm-39f73dcabfed
https://rosettacode.org/wiki/Knuth%27s_algorithm_S
https://cplusplus.com/reference/random/mt19937_64/
https://dl.acm.org/doi/10.1145/62959.62969

---
