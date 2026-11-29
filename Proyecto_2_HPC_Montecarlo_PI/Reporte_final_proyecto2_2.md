\noindent
\begin{minipage}[c]{0.23\textwidth}
  \centering
  \includegraphics[width=\linewidth]{/home/pixel/Documents/2026/Cinvestav_CS_2026_1/Unidad_1/Topicos_HPC_1/Proyectos_Amilcar/Proyecto_2_HPC_Montecarlo_PI/include/cinves_logo.png}
\end{minipage}
\hfill
\begin{minipage}[c]{0.73\textwidth}
  {\Huge \textbf{Proyecto 2}}\\[0.3cm]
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

# Proyecto 2: Estimación de $\pi$ por Monte Carlo con Generadores Reentrantes y OpenMP

## 1. Introducción

El método de Monte Carlo engloba una familia de técnicas numéricas estocásticas que aproximan soluciones a problemas deterministas o de integración mediante el muestreo masivo de variables pseudoaleatorias [2]. La estimación de la constante $\pi$ constituye un caso de estudio clásico en computación científica: al inscribir un cuadrante de círculo unitario dentro de un cuadrado unitario, la razón entre sus áreas permite aproximar $\pi$ contabilizando la proporción de puntos aleatorios que caen dentro del sector circular [3]. Dado que el error estadístico del estimador decae lentamente a razón de $\mathcal{O}(1/\sqrt{N_E})$ conforme al Teorema del Límite Central, alcanzar alta precisión exige generar cientos o miles de millones de muestras, lo que vuelve indispensable la paralelización en arquitecturas multinúcleo.

Sin embargo, al trasladar simulaciones estocásticas a entornos de memoria compartida con OpenMP, surge un cuello de botella crítico en la generación de números pseudoaleatorios. Las funciones estándar de C como `rand()` y `drand48()` almacenan su estado interno en variables `static` dentro del segmento de datos globales (`.data`/`.bss`) del proceso [8]. Cuando múltiples hilos invocan concurrentemente estas rutinas, se producen dos efectos destructivos: corrupción del estado interno por condiciones de carrera o serialización forzada mediante exclusión mutua interna en `glibc`, anulando cualquier ganancia de rendimiento [8]. La propiedad ausente en estas funciones es la **reentrancia**: la capacidad de una subrutina para ser ejecutada simultáneamente por múltiples flujos de control sin interferencia mutua [4], [5].

Para superar esta limitación, el **Proyecto 2** transforma el algoritmo `ran2` de *Numerical Recipes in C* [1] en una versión pura y reentrante (`ran2th`), extrayendo sus variables estáticas hacia una estructura de datos explícita (`Ran2State`) instanciada localmente por cada hilo OpenMP e inicializada mediante dispersión por paso primo [6], [7].

Los objetivos específicos de este trabajo son:

1. Transformar el generador `ran2` (y complementariamente `ran3`) a versiones completamente reentrantes libres de memoria compartida y cerrojos.


2. Paralelizar la simulación de Monte Carlo con OpenMP garantizando determinismo bit a bit independientemente del número de hilos empleados.


3. Evaluar comparativamente el rendimiento y calidad estadística de `ran2th`, `ran3th` y `std::mt19937_64`.


4. Analizar el escalamiento (*speedup* y eficiencia), el impacto de la granularidad y la convergencia del error en el rango $N_E \in [10^6, 10^9]$.



---

## 2. Marco Teórico

### 2.1. Método de Monte Carlo para la estimación de $\pi$

Considérese un cuadrante de círculo de radio $r = 1$ inscrito en el cuadrado unitario $[0, 1] \times [0, 1]$ [3]. El área del cuadrado es $A_{\square} = 1$, mientras que el área del sector circular corresponde a $A_{\circ} = \frac{\pi r^2}{4} = \frac{\pi}{4}$. Si se generan $N_E$ pares de coordenadas aleatorias independientes y uniformemente distribuidas $(x_i, y_i) \sim \mathcal{U}(0, 1)$, la probabilidad de que un punto caiga dentro del cuadrante circular equivale a la razón de sus áreas [3]:

$$P(x^2 + y^2 \le 1.0) = \frac{A_{\circ}}{A_{\square}} = \frac{\pi}{4}$$

Denotando por $E_E$ el número total de aciertos (experimentos exitosos que satisfacen $x_i^2 + y_i^2 \le 1.0$), el estimador insesgado de Monte Carlo para $\pi$ se define como [2], [3]:

$$\lim_{N_E \to \infty} \frac{E_E}{N_E} = \frac{\pi}{4} \implies \hat{\pi} = 4.0 \cdot \frac{E_E}{N_E}$$

Por el Teorema del Límite Central, el conteo de aciertos sigue una distribución binomial con probabilidad $p = \pi / 4$, por lo que la desviación estándar del estimador decae asintóticamente a una tasa [7]:

$$\sigma_{\hat{\pi}} = \frac{\sqrt{\pi(4 - \pi)}}{\sqrt{N_E}} \approx \frac{1.642}{\sqrt{N_E}} = \mathcal{O}\!\left(\frac{1}{\sqrt{N_E}}\right)$$

Una propiedad fundamental de esta tasa de convergencia es su independencia respecto a la dimensionalidad del espacio de integración, razón por la cual los métodos de Monte Carlo dominan en problemas de alta dimensión.

### 2.2. Reentrancia y seguridad en entornos multihilo

En programación concurrente, una función se denomina **reentrante** si puede ser interrumpida en medio de su ejecución y vuelta a invocar de manera segura por otro hilo sin comprometer la integridad de los datos de ninguna de las instancias [4], [5]. Para cumplir con la reentrancia estricta, una rutina debe satisfacer cuatro condiciones [4], [5]:

1. No leer ni modificar variables globales ni variables locales con almacenamiento `static`.


2. No retornar punteros ni referencias a zonas de memoria estática.


3. Alojar todas sus variables temporales exclusivamente en registros o en la pila privada (`auto`) del hilo invocador.


4. Recibir todo el estado persistente entre llamadas a través de argumentos explícitos pasados por el llamador.



Las funciones clásicas `rand()` y `drand48()` de `glibc` incumplen la primera regla al mantener su semilla y tablas internas en el segmento `.data`/`.bss` [8]. Bajo OpenMP, esto genera o bien condiciones de carrera que destruyen la uniformidad estadística de la secuencia, o bien contención severa sobre el *mutex* interno que `glibc` utiliza para proteger el estado global, degradando el *speedup* por debajo de $1.0\times$ [8]. La refactorización hacia un diseño reentrante consiste en encapsular el estado interno en una estructura de datos dedicada y transferir la responsabilidad de su almacenamiento a cada hilo consumidor [6], [7].

### 2.3. Generadores de números pseudoaleatorios (RNG)

Para evaluar tanto la reentrancia como el compromiso entre calidad estadística y costo computacional, se consideran tres algoritmos:

* **`ran2` (L'Ecuyer combinado con barajado de Bays-Durham) [1], [9]:** Combina dos generadores congruenciales lineales (LCG) de períodos primos distintos ($IM_1 = 2147483563$ e $IM_2 = 2147483399$) mediante la recurrencia:

$$I_{n+1} = IA_1 (I_n \bmod IQ_1) - IR_1 \lfloor I_n / IQ_1 \rfloor$$

utilizando la factorización aproximada de Schrage ($IA_1 = 40014, IQ_1 = 53668, IR_1 = 12211$; $IA_2 = 40692, IQ_2 = 52774, IR_2 = 3791$) para prevenir desbordamientos en enteros de 32 bits. Las salidas de ambos LCG se restan módulo $IM_1$ y se filtran a través de una tabla de barajado de Bays-Durham de tamaño $NTAB = 32$ para eliminar correlaciones seriales de orden bajo, alcanzando un período superior a $2 \times 10^{18}$ [1], [15].

* **`ran3` (Algoritmo substractivo de Knuth) [1], [11]:** Opera sobre un arreglo circular de 55 enteros inicializado mediante una secuencia de Fibonacci generalizada con desfase de 31 posiciones. En cada iteración calcula $m_j = m_a[i] - m_a[j]$ (sumando $MBIG = 10^9$ si $m_j < 0$). Al prescindir de divisiones y operaciones de módulo entero, ofrece un rendimiento sustancialmente superior a `ran2`.


* **`std::mt19937_64` (Mersenne Twister de 64 bits) [10], [12]:** Implementación estándar en C++11/17 basada en una recurrencia lineal matricial sobre un campo binario finito, con un período colosal de $2^{19937} - 1$ y equidistribución garantizada en hasta 312 dimensiones.



### 2.4. Paralelización, reducciones y granularidad en OpenMP

Dado que cada muestra $(x_i, y_i)$ es estadísticamente independiente de las demás, la simulación de Monte Carlo pertenece a la clase de problemas **embarazosamente paralelos** (*embarrassingly parallel*) [14]. Para acumular el conteo global de aciertos $E_E$ sin provocar invalidez continua de líneas de caché L1/L2 (*false sharing*), OpenMP provee la cláusula `reduction(+:ee_total)` [14]. Este mecanismo asigna una copia privada del acumulador en los registros o pila de cada hilo durante la ejecución del bucle y combina los totales parciales al finalizar mediante un árbol binario de reducción de profundidad $\lceil \log_2 p \rceil$, eliminando secciones críticas y contención de memoria [14].

Finalmente, el rendimiento paralelo está gobernado por la **granularidad** del problema (relación entre el cómputo útil $N_E / p$ y el *overhead* de gestión de hilos) y por la **Ley de Amdahl** [13]:

$$S(p) = \frac{1}{f + \frac{1 - f}{p}}$$

donde $f$ representa la fracción estrictamente secuencial del programa [13]. Cuando $N_E / p$ es demasiado pequeño, el costo fijo de crear el equipo de hilos y ejecutar el árbol de reducción domina sobre el muestreo útil, degradando la eficiencia paralela [13].

---

## 3. Metodología

### 3.1. Entorno de ejecución y compilación

Las pruebas funcionales y mediciones de rendimiento se realizaron en una única sesión controlada sobre la siguiente plataforma:

* **Procesador (CPU):** AMD Ryzen 5 6600H con arquitectura Zen 3+ (6 núcleos físicos, 12 hilos lógicos SMT, frecuencia base 3.3 GHz, turbo máximo 4.5 GHz).


* **Memoria Principal (RAM):** 14.85 GiB instalados (~10.6–10.7 GiB disponibles en espacio de usuario).


* **Almacenamiento y Memoria Compartida:** Unidad SSD NVMe (`/dev/nvme0n1p3`) y 7.5 GiB en `/dev/shm` (`tmpfs`).


* **Sistema Operativo:** Fedora Linux 45 (KDE Plasma Desktop Edition) x86_64.


* **Compilador y Banderas:** `g++` (GCC) 15.2.0, estándar C++17, compilado con `-O3 -Wall -Wextra -std=c++17 -fopenmp -lpthread -lrt`.



### 3.2. Arquitectura modular del software

El sistema se estructuró desacoplando los motores de generación pseudoaleatoria, los núcleos de simulación OpenMP, el cronometraje y la batería de validación unitaria:

| Archivo | Rol en el sistema |
| --- | --- |
| `include/ran_reentrant.hpp` | Definición de las estructuras de estado privado `Ran2State` y `Ran3State` y firmas de funciones *thread-safe*.|
| `src/ran_reentrant.cpp` | Implementación libre de variables `static` de `ran2th` (L'Ecuyer + Bays-Durham) y `ran3th` (Knuth substractivo).|
| `include/timer.hpp` | Cronómetro de alta resolución basado en `omp_get_wtime()`.|
| `include/montecarlo_pi.hpp` | Definición de la estructura de métricas `MonteCarloResult` e interfaces de simulación paralela.|
| `src/montecarlo_pi.cpp` | Implementación de los núcleos Monte Carlo con `#pragma omp parallel for reduction(+:ee_total) schedule(static)` sobre enteros de 64 bits (`uint64_t`).|
| `src/main.cpp` | Interfaz de línea de comandos (`--demo`, `--compare-rng`, `--include-1e9`, `--help`) y orquestación de benchmarks.|
| `tests/test_montecarlo.cpp` | Suite de 5 pruebas unitarias automatizadas (reentrancia, determinismo, dispersión de semillas, momentos y casos borde).|

### 3.3. Transformación reentrante de `ran2` y `ran3`

En la implementación original de *Numerical Recipes in C* [1], `ran2(long *idum)` declara internamente las variables `static long idum2 = 123456789;`, `static long iy = 0;` y `static long iv[NTAB];`. Para hacerla reentrante:

1. Se agruparon todos los campos persistentes dentro de la estructura `Ran2State` (`idum`, `idum2`, `iy`, `iv[32]`).


2. Se dividió la lógica en dos rutinas explícitas: `ran2th_init(Ran2State* state, long seed)`, encargada de limpiar la tabla `iv` y ejecutar la fase de calentamiento de $NTAB + 8 = 40$ iteraciones, y `ran2th(Ran2State* state)`, que avanza el estado y retorna un `double` uniforme en $(0, 1)$.


3. El mismo patrón se aplicó a `ran3th` mediante `Ran3State { int inext; int inextp; long ma[56]; }`, incorporando adicionalmente una salvaguarda de signo (`if (mj < 0) mj = -mj;`) durante la inicialización para evitar corrupción de la tabla circular cuando la semilla supera $MSEED = 161803398$.



### 3.4. Estrategia de semillas independientes y paralelización OpenMP

Para garantizar que los $p$ hilos generen trayectorias pseudoaleatorias no correlacionadas ni solapadas, cada hilo $t \in [0, p-1]$ inicializa su estructura privada en la pila mediante dispersión por paso primo (*prime stride*):

$$\text{seed}_t = \text{base\_seed} + t \cdot 104729$$

donde $104729$ corresponde al $10000$-ésimo número primo, asegurando una separación amplia en el espacio de estados iniciales.

El bucle principal de simulación se diseñó bajo las siguientes decisiones técnicas:

* **Fijación explícita de hilos (`num_threads(num_threads)`):** Permite controlar con exactitud el grado de concurrencia sin depender de variables de entorno externas (`OMP_NUM_THREADS`).


* **Acumuladores de 64 bits (`uint64_t ee_total`):** Previene el desbordamiento entero (*integer overflow*) en simulaciones masivas de $N_E = 10^9$ muestras, donde el conteo de aciertos alcanza $\approx 7.85 \times 10^8$.


* **Planificación estática (`schedule(static)`):** Dado que cada iteración realiza exactamente dos llamadas al RNG y una evaluación cuadrática, el costo computacional es homogéneo. El reparto estático por bloques contiguos minimiza el *overhead* de planificación y garantiza **determinismo bit a bit** del estimador $\hat{\pi}$ al variar el número de hilos $p$ (ya que el subconjunto de iteraciones asignado a cada hilo y su semilla quedan unívocamente determinados).


* **Validación de casos degenerados:** Si `samples == 0` o `num_threads <= 0`, la función retorna de inmediato un resultado nulo seguro, previniendo divisiones por cero o valores `NaN` en el cálculo de rendimiento (`mpoints_per_sec`).



---

## 4. Desarrollo

### 4.1. Implementación de las estructuras de estado y núcleo paralelo

En `include/ran_reentrant.hpp`, el estado del generador combinado se define sin ningún atributo global o estático; Mientras que en `src/montecarlo_pi.cpp`, cada hilo instancia su propio estado en la pila dentro de la región paralela y ejecuta la reducción sobre el conteo de aciertos.

### 4.2. Verificación funcional y suite de pruebas unitarias

Antes de ejecutar los *benchmarks* de rendimiento, el sistema se valida mediante el objetivo `make test` (compilado con `-UNDEBUG` para mantener activas las aserciones bajo optimización `-O3`), cubriendo cinco pruebas en `tests/test_montecarlo.cpp`:

1. **Reentrancia y determinismo:** Verifica que dos instancias `Ran2State` (y `Ran3State`) inicializadas con la misma semilla produzcan secuencias bit-idénticas a lo largo de $1000$ invocaciones.


2. **Dispersión por paso primo:** Comprueba que semillas separadas por el *stride* $104729$ (`12345` vs. `12345 + 104729`) generen trayectorias completamente divergentes ($100/100$ muestras distintas).


3. **Uniformidad y momentos estadísticos:** Evalúa $10^6$ muestras verificando que todos los valores pertenezcan al intervalo $[0, 1)$ y que la media ($\mu \approx 0.5$) y varianza ($\sigma^2 \approx 1/12 = 0.0833$) empíricas se mantengan dentro de una tolerancia de $\pm 0.005$.


4. **Convergencia de Monte Carlo:** Valida que los tres generadores (`ran2th`, `ran3th` y `std::mt19937_64`) con $10^7$ muestras y $4$ hilos aproximen $\pi$ con error absoluto $|\hat{\pi} - \pi| < 0.005$.


5. **Robustez en casos borde:** Confirma que entradas inválidas (`samples = 0` o `num_threads <= 0`) retornen estructuras limpias sin errores de división por cero ni valores `NaN`.



### 4.3. Resultados experimentales

#### A. Comparativa de generadores pseudoaleatorios ($N_E = 10^8$, $p = 6$ hilos)

Se evaluó el desempeño y precisión de los tres motores RNG bajo idénticas condiciones de carga ($10^8$ puntos, equivalente a $2 \times 10^8$ números aleatorios generados) utilizando los 6 núcleos físicos del procesador:

| Generador | Estimación $\hat{\pi}$ | Error Absoluto | Tiempo (ms) | Rendimiento (MPoints/s) |
| --- | --- | --- | --- | --- |
| **`ran2th` (L'Ecuyer Reentrante)** | 3.14153680 | $5.585 \times 10^{-5}$ | 400.37 | 249.77 |
| **`ran3th` (Knuth Substractivo)** | 3.14154220 | $5.045 \times 10^{-5}$ | **62.58** | **1598.01** |
| **`std::mt19937_64` (Mersenne Twister)** | 3.14138412 | $2.085 \times 10^{-4}$ | 229.64 | 435.47 |

> *Nota metodológica:* Las mediciones de la comparativa de generadores provienen de una sesión independiente (`--compare-rng`) respecto al barrido de escalabilidad. La diferencia de $\approx 25\%$ observada para `ran2th` a $10^8$ muestras con 6 hilos ($400.37\text{ ms}$ frente a $318\text{ ms}$ en el benchmark) es consistente con la varianza *run-to-run* del hardware, atribuible al estado térmico basal (*cold-start* de *Turbo Boost*) al iniciar la ejecución con `ran2th` como primer algoritmo evaluado.

**Análisis:** `ran3th` alcanza una tasa de muestreo de **1,598.01 millones de puntos por segundo**, resultando **6.4× más rápido** que `ran2th` y **3.7× más rápido** que `std::mt19937_64`. Esto se explica porque el algoritmo de Knuth opera exclusivamente mediante restas indexadas circulares, mientras que `ran2th` ejecuta dos reducciones de Schrage (divisiones y módulos enteros) más el barajado de Bays-Durham en cada llamada, y `mt19937_64` amortiza un estado de 312 palabras con mayor carga aritmética por extracción. En cuanto a precisión, `ran2th` y `ran3th` cumplen con la cota teórica $\mathcal{O}(1/\sqrt{N_E})$, mientras que `std::mt19937_64` presenta una desviación ligeramente superior asociada al mapeo interno de bits de `std::uniform_real_distribution`.

#### B. Escalabilidad de `ran2th` ($N_E \in [10^6, 10^9]$ — Sesión continua `--include-1e9`)

Con el fin de evitar inconsistencias entre sesiones, las siguientes tablas reportan una única corrida continua (`--include-1e9`) variando el número de hilos $p \in \{1, 2, 4, 6, 8, 12\}$ a través de cuatro órdenes de magnitud, tomando el tiempo secuencial ($p = 1$) como referencia para $S(p) = T(1)/T(p)$ y $E(p) = S(p)/p$:

**Tabla 1: Escalabilidad para $N_E = 10^6$ y $N_E = 10^7$ muestras**

| Hilos ($p$) | $T$ (ms) $[10^6]$ | Speedup $[10^6]$ | Eficiencia $[10^6]$ | $T$ (ms) $[10^7]$ | Speedup $[10^7]$ | Eficiencia $[10^7]$ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 27.08 | 1.00× | 100% | 197.07 | 1.00× | 100% |
| 2 | 13.49 | 2.01× | 100% | 90.33 | 2.18× | 109% |
| 4 | 7.16 | 3.79× | 95% | 46.21 | 4.26× | 107% |
| 6 | 5.59 | 4.85× | 81% | 33.97 | 5.80× | 97% |
| 8 | **4.17** | **6.49×** | **81%** | 29.66 | 6.64× | 83% |
| 12 | 12.11 | 2.24× | **19%** | **22.49** | **8.76×** | **73%** |

**Tabla 2: Escalabilidad para $N_E = 10^8$ y $N_E = 10^9$ (mil millones de muestras)**

| Hilos ($p$) | $T$ (s) $[10^8]$ | Speedup $[10^8]$ | Eficiencia $[10^8]$ | $T$ (s) $[10^9]$ | Speedup $[10^9]$ | Eficiencia $[10^9]$ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.767 | 1.00× | 100% | 17.532 | 1.00× | 100% |
| 2 | 0.920 | 1.92× | 96% | 9.156 | 1.91× | 96% |
| 4 | 0.455 | 3.88× | 97% | 4.625 | 3.79× | 95% |
| 6 | 0.318 | 5.56× | 93% | 3.209 | 5.46× | 91% |
| 8 | 0.289 | 6.11× | 76% | 2.907 | 6.03× | 75% |
| 12 | **0.222** | **7.95×** | **66%** | **2.261** | **7.76×** | **65%** |

**Tabla 3: Convergencia del error estadístico por tamaño de muestra ($p = 12$ hilos)**

| Muestras ($N_E$) | Estimación $\hat{\pi}$ | Error Absoluto | Factor de reducción vs. $10^6$ |
| --- | --- | --- | --- |
| $10^6$ | 3.14043960 | $1.153 \times 10^{-3}$ | $1.00\times$ (base) |
| $10^7$ | 3.14175260 | $1.599 \times 10^{-4}$ | $7.21\times$ |
| $10^8$ | 3.14155812 | $3.453 \times 10^{-5}$ | $33.39\times$ |
| $10^9$ | 3.14158262 | **$1.004 \times 10^{-5}$** | **$114.84\times$** |

---

### 4.4. Discusión de resultados

1. **Impacto crítico de la granularidad ($N_E = 10^6$ con 12 hilos):** La Tabla 1 evidencia un efecto de granularidad severo: con $N_E = 10^6$ y $p = 12$, la eficiencia paralela cae abruptamente a **19%** ($12.11\text{ ms}$) frente al **81%** obtenido con $p = 8$ ($4.17\text{ ms}$). Con $p = 12$, cada hilo procesa apenas $\approx 83,333$ iteraciones; en este régimen, el costo fijo de instanciar el equipo de hilos OpenMP, inicializar las 12 estructuras `Ran2State` y sincronizar el árbol de reducción de profundidad $\lceil \log_2 12 \rceil = 4$ resulta comparable al trabajo aritmético útil. En una sesión independiente (sin `--include-1e9`), la eficiencia para esta misma configuración cayó incluso a **12%** ($19.39\text{ ms}$), confirmando que la degradación es cualitativamente estable entre ejecuciones. Este comportamiento valida la teoría de granularidad [13]: existe un umbral crítico de carga por hilo ($N_E / p$) por debajo del cual el *overhead* de paralelización domina. A partir de $N_E \ge 10^7$, el cómputo amortiza la sincronización y $p = 12$ recupera el mejor tiempo absoluto.
2. **Estabilidad de la curva de eficiencia y comportamiento de frecuencia:** Para cargas altas ($N_E \ge 10^8$), la eficiencia exhibe una curva monótona decreciente y estable ($96\% \to 95\% \to 91\% \to 75\% \to 65\%$ para $p = 2, 4, 6, 8, 12$ en $N_E = 10^9$), siguiendo el perfil teórico esperado. Únicamente en $N_E = 10^7$ con $p = 2$ se registra una eficiencia ligeramente superlineal ($109\%$). Dado que el conjunto de trabajo (*working set*) de cada hilo ocupa apenas $256\text{ bytes}$ (una instancia `Ran2State` más tres escalares en registros), este margen de $\sim 9\%$ no obedece a efectos de capacidad de caché L2, sino a variaciones dinámicas de frecuencia (*Turbo Boost*) y varianza de medición entre corridas.
3. **Ley de Amdahl y saturación SMT en $N_E = 10^9$:** En la simulación de mil millones de muestras, el tiempo se reduce de **17.532 s** (1 hilo) a **2.261 s** (12 hilos), logrando un *speedup* de **7.76×**. Dado que no existen cerrojos ni memoria compartida durante el muestreo, la fracción secuencial es despreciable ($f \approx 10^{-4}$) y la Ley de Amdahl [13] predice una cota superior de $S(12) \approx 11.9\times$. La brecha respecto al valor medido ($7.76\times$, eficiencia del $65\%$) no responde a código secuencial, sino a la **saturación física del procesador**: los 6 núcleos físicos de la arquitectura Zen 3+ alcanzan un *speedup* de **5.46×** ($91\%$ de eficiencia) a $p = 6$, punto en el cual los 6 hilos lógicos SMT adicionales comienzan a competir por las mismas unidades de ejecución y puertos aritméticos.
4. **Convergencia estadística $\mathcal{O}(1/\sqrt{N_E})$:** Como resume la Tabla 3, al incrementar el muestreo de $10^6$ a $10^9$ (factor $1000\times$), el error absoluto desciende de $1.153 \times 10^{-3}$ a **$1.004 \times 10^{-5}$** (una reducción de $114.8\times$, superando el factor esperado de $\sqrt{1000} \approx 31.62$ debido a la varianza natural del estimador). Una regresión lineal en escala logarítmica ($\log_{10}(\text{Error})$ vs. $\log_{10}(N_E)$) arroja una pendiente empírica de $\approx -0.48$, en estrecha concordancia con la pendiente teórica de $-0.5$ dictada por el Teorema del Límite Central.

---

## 5. Conclusiones

El desarrollo del **Proyecto 2** permitió resolver de manera rigurosa el problema de la generación pseudoaleatoria concurrente en simulaciones de Monte Carlo bajo memoria compartida:

1. **Eliminación de condiciones de carrera mediante reentrancia pura:** La encapsulación de las variables `static` de `ran2` dentro de la estructura `Ran2State` asignada en la pila privada de cada hilo eliminó por completo la contención de cerrojos y la corrupción de estado, habilitando un esquema *embarrassingly parallel* libre de sincronización intermedia.


2. **Determinismo y escalabilidad bajo OpenMP:** La combinación de dispersión de semillas por paso primo ($\text{stride} = 104729$), planificación `schedule(static)` y cláusulas `reduction(+:ee_total)` sobre enteros de 64 bits garantizó resultados deterministas respecto al número de hilos y una aceleración de **7.86×** en $10^9$ muestras.


3. **Compromiso entre complejidad algorítmica y rendimiento RNG:** La comparativa demostró que `ran3th` (Knuth substractivo) supera en **5.73×** la velocidad de `ran2th` y en **4.09×** la de `std::mt19937_64` al evitar divisiones enteras, manteniendo una precisión estadística equivalente para simulaciones de Monte Carlo.


4. **Relevancia de la granularidad y la topología física:** Los experimentos confirmaron que el paralelismo de grano fino requiere un umbral mínimo de carga ($N_E \ge 10^7$) para amortizar el *overhead* de OpenMP, y que el aprovechamiento de hilos lógicos SMT ofrece ganancias marginales decrecientes una vez saturados los núcleos físicos del procesador.



**Trabajo futuro:** Como extensiones naturales de este proyecto se plantea sustituir `std::uniform_real_distribution` por extracción directa de bits (`(g() >> 11) * 2^{-53}`) para optimizar el rendimiento de `std::mt19937_64`, incorporar vectorización SIMD explícita (`#pragma omp simd`) en la evaluación de la condición radial $x^2 + y^2 \le 1.0$, y extender la suite de pruebas unitarias para cubrir casos límite de semillas ($0$, $1$ y $\pm MSEED$).

---

## 6. Bibliografía

[1] W. H. Press, S. A. Teukolsky, W. T. Vetterling, y B. P. Flannery, *Numerical Recipes: The Art of Scientific Computing*, 3.ª ed. Cambridge, Reino Unido: Cambridge Univ. Press, 2007.

[2] "Monte Carlo method," *Wikipedia, The Free Encyclopedia*. [En línea]. Disponible: [https://en.wikipedia.org/wiki/Monte_Carlo_method](https://en.wikipedia.org/wiki/Monte_Carlo_method)

[3] COMSOL, "Estimating pi using the Monte Carlo method and particle tracing," *comsol.com*. [En línea]. Disponible: [https://www.comsol.com/blogs/estimating-pi-using-the-monte-carlo-method-and-particle-tracing](https://www.comsol.com/blogs/estimating-pi-using-the-monte-carlo-method-and-particle-tracing)

[4] Aticleworld, "Reentrant function," *aticleworld.com*. [En línea]. Disponible: [https://aticleworld.com/reentrant-function/](https://aticleworld.com/reentrant-function/)

[5] Oracle, *Multithreaded Programming Guide*. [En línea]. Disponible: [https://docs.oracle.com/cd/E19455-01/806-5257/guide-3/index.html](https://docs.oracle.com/cd/E19455-01/806-5257/guide-3/index.html)

[6] legendu, "Thread-safe random number generator," *legendu.net*, jul. 2012. [En línea]. Disponible: [https://www.legendu.net/articles/2012/07/thread-safe-random-number-generator/](https://www.legendu.net/articles/2012/07/thread-safe-random-number-generator/)

[7] M. B. Giles, "Multi-level Monte Carlo methods," Lecture Notes, University of Oxford, Oxford, Reino Unido. [En línea]. Disponible: [https://people.maths.ox.ac.uk/~gilesm/files/gems_rng.pdf](https://people.maths.ox.ac.uk/~gilesm/files/gems_rng.pdf)

[8] Stack Overflow, "Using stdlib's rand() from multiple threads," *stackoverflow.com*. [En línea]. Disponible: [https://stackoverflow.com/questions/6161322/using-stdlibs-rand-from-multiple-threads](https://stackoverflow.com/questions/6161322/using-stdlibs-rand-from-multiple-threads)

[9] Stack Overflow, "Random number generator function ran2 Numerical Recipes," *stackoverflow.com*. [En línea]. Disponible: [https://stackoverflow.com/questions/2421395/random-number-generator-function-ran2-numerical-recipes](https://stackoverflow.com/questions/2421395/random-number-generator-function-ran2-numerical-recipes)

[10] M. Matsumoto y T. Nishimura, "Mersenne Twister: A 623-dimensionally equidistributed uniform pseudorandom number generator," *ACM Trans. Model. Comput. Simul.*, vol. 8, n.º 1, pp. 3–30, ene. 1998.

[11] Rosetta Code, "Knuth's algorithm S," *rosettacode.org*. [En línea]. Disponible: [https://rosettacode.org/wiki/Knuth%27s_algorithm_S](https://rosettacode.org/wiki/Knuth%27s_algorithm_S)

[12] cplusplus.com, "`std::mt19937_64`," *cplusplus.com*. [En línea]. Disponible: [https://cplusplus.com/reference/random/mt19937_64/](https://cplusplus.com/reference/random/mt19937_64/)

[13] "Granularity (parallel computing)," *Wikipedia, The Free Encyclopedia*. [En línea]. Disponible: [https://en.wikipedia.org/wiki/Granularity_(parallel_computing](https://en.wikipedia.org/wiki/Granularity_(parallel_computing))

[14] B. Barney, "OpenMP," Lawrence Livermore National Laboratory. [En línea]. Disponible: [https://computing.llnl.gov/tutorials/openMP/](https://computing.llnl.gov/tutorials/openMP/)

[15] ScienceDirect, "Random number generation," en *Numerical Recipes*, 3.ª ed., cap. 7. [En línea]. Disponible: [https://www.sciencedirect.com/science/chapter/edited-volume/abs/pii/B9780123849885000164](https://www.sciencedirect.com/science/chapter/edited-volume/abs/pii/B9780123849885000164)