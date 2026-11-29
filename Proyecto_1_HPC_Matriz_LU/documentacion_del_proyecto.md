¿Como determinar el determinante de A teniendo LU?
Det(A)=Det(L)*Det(U)
Det de la matriz L siempre sera 1!
Det de la matriz U es el producto de Us en la diagonal, por lo que:
Det(A)=mult_{i=1}^n U_{ii}

Proyecto Final 1 (2) Paralelizar con OpenMP
Conocer granularidad, OMP, etc. para pensar correctamente:
1. Encontrar el inverso de una matriz dada una matriz cuadrada A pertenece a los reales^nxn
2. Encontrar AX=1

Para esto se utiliza la factorización LU: dada una matriz A cuadrada de nxn, existen dos matrices L,U cuadradas, donde L es una matriz triangular inferior con 1s en su diagonal principal, y U es una matriz triangular superior.
Primero encontrar la factorizacion A=LU.
AX=1-> L[UX] = 1
Ly=1
ux=y


El **algoritmo de Doolittle** es un método de descomposición matricial que factoriza una matriz cuadrada $A$ de tamaño $n \times n$ en el producto de dos matrices:

$$A = L \cdot U$$

---

$L$ (Lower): Matriz triangular inferior con **$1$s en la diagonal principal** (definición característica del método de Doolittle).

---

$U$ (Upper): Matriz triangular superior con la diagonal libre.

---

## 1. Definición para una matriz $4 \times 4$

Para una matriz $4 \times 4$, el sistema matricial se plantea como:

$$\begin{pmatrix} a_{11} & a_{12} & a_{13} & a_{14} \\  a_{21} & a_{22} & a_{23} & a_{24} \\  a_{31} & a_{32} & a_{33} & a_{34} \\  a_{41} & a_{42} & a_{43} & a_{44} \end{pmatrix} = \begin{pmatrix} 1 & 0 & 0 & 0 \\  l_{21} & 1 & 0 & 0 \\  l_{31} & l_{32} & 1 & 0 \\  l_{41} & l_{42} & l_{43} & 1 \end{pmatrix} \begin{pmatrix} u_{11} & u_{12} & u_{13} & u_{14} \\  0 & u_{22} & u_{23} & u_{24} \\  0 & 0 & u_{33} & u_{34} \\  0 & 0 & 0 & u_{44} \end{pmatrix}$$

(Nota: En matemáticas/programación orientada a 1-based indexing se usa de $1$ a $4$, equivalente a los índices $0$ a $3$ de tus apuntes).

---

## 2. Desarrollo Paso a Paso del Algoritmo

Para resolver las incógnitas ($l_{ij}$ y $u_{ij}$), se realiza la multiplicación de filas de $L$ por columnas de $U$ de forma ordenada por etapas:

### **Etapa 1: Primera fila de $U$ y primera columna de $L$**

Multiplicamos la **fila 1 de $L$** por cada columna de $U$:

* $a_{11} = (1)(u_{11}) + (0)(0) + (0)(0) + (0)(0) \implies \mathbf{u_{11} = a_{11}}$
* $a_{12} = (1)(u_{12}) + (0)(u_{22}) + (0)(0) + (0)(0) \implies \mathbf{u_{12} = a_{12}}$
* $a_{13} = (1)(u_{13}) + (0)(u_{23}) + (0)(0) + (0)(0) \implies \mathbf{u_{13} = a_{13}}$
* $a_{14} = (1)(u_{14}) + (0)(u_{24}) + (0)(0) + (0)(0) \implies \mathbf{u_{14} = a_{14}}$

> **Regla:** La primera fila de $U$ es idéntica a la primera fila de $A$.

Multiplicamos las **filas 2, 3 y 4 de $L$** por la **columna 1 de $U$**:

* $a_{21} = l_{21} u_{11} \implies \mathbf{l_{21} = \frac{a_{21}}{u_{11}}}$
* $a_{31} = l_{31} u_{11} \implies \mathbf{l_{31} = \frac{a_{31}}{u_{11}}}$
* $a_{41} = l_{41} u_{11} \implies \mathbf{l_{41} = \frac{a_{41}}{u_{11}}}$

---

### **Etapa 2: Segunda fila de $U$ y segunda columna de $L$**

Multiplicamos la **fila 2 de $L$** por las columnas 2, 3 y 4 de $U$:

* $a_{22} = l_{21} u_{12} + (1)(u_{22}) \implies \mathbf{u_{22} = a_{22} - l_{21} u_{12}}$
* $a_{23} = l_{21} u_{13} + (1)(u_{23}) \implies \mathbf{u_{23} = a_{23} - l_{21} u_{13}}$
* $a_{24} = l_{21} u_{14} + (1)(u_{24}) \implies \mathbf{u_{24} = a_{24} - l_{21} u_{14}}$

Multiplicamos las **filas 3 y 4 de $L$** por la **columna 2 de $U$**:

* $a_{32} = l_{31} u_{12} + l_{32} u_{22} \implies \mathbf{l_{32} = \frac{a_{32} - l_{31} u_{12}}{u_{22}}}$
* $a_{42} = l_{41} u_{12} + l_{42} u_{22} \implies \mathbf{l_{42} = \frac{a_{42} - l_{41} u_{12}}{u_{22}}}$

---

### **Etapa 3: Tercera fila de $U$ y tercera columna de $L$**

Multiplicamos la **fila 3 de $L$** por las columnas 3 y 4 de $U$:

* $a_{33} = l_{31} u_{13} + l_{32} u_{23} + (1)(u_{33}) \implies \mathbf{u_{33} = a_{33} - l_{31} u_{13} - l_{32} u_{23}}$
* $a_{34} = l_{31} u_{14} + l_{32} u_{24} + (1)(u_{34}) \implies \mathbf{u_{34} = a_{34} - l_{31} u_{14} - l_{32} u_{24}}$

Multiplicamos la **fila 4 de $L$** por la **columna 3 de $U$**:

* $a_{43} = l_{41} u_{13} + l_{42} u_{23} + l_{43} u_{33} \implies \mathbf{l_{43} = \frac{a_{43} - l_{41} u_{13} - l_{42} u_{23}}{u_{33}}}$

---

### **Etapa 4: Cuarta fila de $U$**

Multiplicamos la **fila 4 de $L$** por la **columna 4 de $U$**:

* $a_{44} = l_{41} u_{14} + l_{42} u_{24} + l_{43} u_{34} + (1)(u_{44}) \implies \mathbf{u_{44} = a_{44} - l_{41} u_{14} - l_{42} u_{24} - l_{43} u_{34}}$

---

## 3. Ecuaciones Generales (Formulación Sumatoria)

Para cualquier elemento en una matriz $n \times n$ (usando índices base 1):

1. **Para la matriz $U$ (donde $i \le j$):**

$$u_{ij} = a_{ij} - \sum_{k=1}^{i-1} l_{ik} u_{kj}$$



2. **Para la matriz $L$ (donde $i > j$):**

$$l_{ij} = \frac{a_{ij} - \sum_{k=1}^{j-1} l_{ik} u_{kj}}{u_{jj}}$$



---

## 4. Ejemplo Práctico

Dada la matriz $A$:

$$A = \begin{pmatrix} 2 & 1 & -1 & 3 \\  4 & 5 & 0 & 7 \\  -2 & 2 & 8 & 0 \\  6 & 9 & 1 & 18 \end{pmatrix}$$

1. **Fila 1 de $U$:** $u_{11}=2, u_{12}=1, u_{13}=-1, u_{14}=3$
2. **Columna 1 de $L$:** $l_{21}=4/2=2$, $l_{31}=-2/2=-1$, $l_{41}=6/2=3$
3. **Fila 2 de $U$:**
* $u_{22} = 5 - (2)(1) = 3$
* $u_{23} = 0 - (2)(-1) = 2$
* $u_{24} = 7 - (2)(3) = 1$


4. **Columna 2 de $L$:**
* $l_{32} = \frac{2 - (-1)(1)}{3} = \frac{3}{3} = 1$
* $l_{42} = \frac{9 - (3)(1)}{3} = \frac{6}{3} = 2$


5. **Fila 3 de $U$:**
* $u_{33} = 8 - [(-1)(-1) + (1)(2)] = 8 - (1 + 2) = 5$
* $u_{34} = 0 - [(-1)(3) + (1)(1)] = 0 - (-3 + 1) = 2$


6. **Columna 3 de $L$:**
* $l_{43} = \frac{1 - [(3)(-1) + (2)(2)]}{5} = \frac{1 - (-3 + 4)}{5} = \frac{0}{5} = 0$


7. **Fila 4 de $U$:**
* $u_{44} = 18 - [(3)(3) + (2)(1) + (0)(2)] = 18 - (9 + 2 + 0) = 7$



**Resultado:**

$$L = \begin{pmatrix} 1 & 0 & 0 & 0 \\  2 & 1 & 0 & 0 \\  -1 & 1 & 1 & 0 \\  3 & 2 & 0 & 1 \end{pmatrix}, \quad U = \begin{pmatrix} 2 & 1 & -1 & 3 \\  0 & 3 & 2 & 1 \\  0 & 0 & 5 & 2 \\  0 & 0 & 0 & 7 \end{pmatrix}$$

haciendo la lista de dependencias, no se puede obtener l_21, l_31, l_41 sin haber calculado U_11.
De la misma manera, u_12 no depende de nadie
                    u_22 depende de l_21 y de u_12
                    l_32 depende de u_22 y de l_31
                    l_42 depende de u_22 y de l_41

                    u_13 no depende de nadie
                    u_23 depende de u_13 y de l_21
                    u_33 depende de u_23 y de l_32
                    l_43 depende de u_33 y de l_42

                    u_14 no depende de nadie
                    u_24 depende de u_14 y de l_21
                    u_34 depende de u_24 y l_32
                    u_44 depende de u_34 y l_43

Grafo de dependencias funcionales <- Siempre se tiene que hacer para tener idea de como paralelizar/ conocer los elementos concurrentes...
Es lo que se tiene que visualizar antes de hacer la paralelizacion. se hace el siguiente truco:
U_11 u_12 u_13 u_14
l_21 u_22 u_23 u_24
l_31 l_32 u_33 u_34
l_41 l_42 l_43 u_44
Se puede ajustar: en paralelo se calcular de la siguiente manera para calcular los hilos:
paso 1: U_11
paso 2: u_12 l_21
paso 3: u_13 u_22 l_31
paso 4: u_14 u_23 l_32 l_41
paso 5: u_24 u_33 l_42
paso 6: u_34 l_43
paso 7: u_44

para una matriz nxn, se tienen que hacer 2n-1 pasos
todos los hilos tienen que contar cuantos pasos van, para saber cuando arrancar cada paso.
De esta manera se paraleliza, con el control de pasos...
si tenemos menos hilos que el tamaño del problema, se tienen diferentes estrategias de sincronizacion de hilos.
Factorizacion de matriz 500x500, o 512x512 con 8 hilos...

A=LU
AX=LUX=1
y=UX entonces Ly=1
UX=y

podemos ver que el grafo de dependencias funcionales de ly=1 es:
y_ij=sum_{k=1}^{i-1} l_{ij}*y_{kj}
**matriz l** * **matriz y** = **matriz identidad**
se puede paralelizar por columnas en un nxn

una vez que encontramos y, podemos obtener X:
**matriz u** * **matriz x** = **matriz y**
encontramos que el grafo de dependencias de ux=y se resuelve en columnas de abajo hacia arriba a diferencia de ly=1.
finalmente encontramos que x_ij=y_ij-[sum_{k=i+1}^{n} u_{ik} * x_{kj}]/u_ii <- la sumatoria va en sentido inverso!...

Por ende, este es el proyecto final 1.
Cada proyecto debe ser independiente del otro, no debe de haber interacciones.