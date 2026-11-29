Calculo de pi con montecarlo usando el método de rand no reentrante con OMP (Limite de fecha de entrega: igual que el proyecto 1 = 10 de diciembre) Se tiene que hacer modificaciones a ran2th. Paralelizar con OpenMP


Uno de los métodos de validacion son el método de MonteCarlo

Cuando tenemos que explciar algo y no hay formulacion, en lugar de metodo analitico, se usa montecarlo.
Es conteo estadistico.

Cálculo pi

Si se tiene un circulo de radio 1 el area del circulo es pi.
Se tiene un numero de experimentos total NE de 1 millon, esto nos ayudara a generar un NE que nos dice cuantos aciertos hay dentro del circulo con la cantidad de experimentos exitosos EE donde almacenaremos los aciertos dentro del circulo.

pi aproximadamente es EE/NE*4

double pi_montecarlo(int ne){
    int i;
    int ee=0;
    // generamos dos numeros aleatorios
    srand(); // inicializador de semilla
    for(i=0;i<ne;i++){
        x=rand(); // suponiendo que te de entre 0 y 1
        y=rand();
        // verificamos que sqrt(x*x+y*y)<= 1 que es equivalente de tener x²+y² <= 1
        if(x*x+y*y<=1.0){
            ee++;
        }
    }
    return 4.0*(ee/ne);
}

Esto se podria paralelizar rapidamente sin embargo, rand nos da problemas. los numeros de generadores aleatorias no son funciones reentrantes, esto significa, en multiples hilos no se puede trabajar este tipo de funciones, (RAND es una funcion no reentrante)
como hacer una funcion reentrante para numeros aleatorios?

funcion ran2 del libro de numerical recipes in C.
Es importante recordar:
Pila, código y datos.
En datos vive la memoria compartida (Como el DMA Direct Memory Access), memoria dinamica o pool, la memoria global.

numeros pseudoaleatorios dependen del anterior numero aleatorio definido, este suele ser el idum o la semilla.
el static de C nos dice que ese valor se permanecera siempre igual. aqui se almacena en la memoria global.
tener estas variables en static nos permite que al ser variables de tipo global nos ayuda a tener un esquema monitor, al tener esas variables estaticas es lo que hace que no sean reentrantes.

How to write a reentrant function? Do not access global variables in the function body, do not use static local variables, and insist on using only default (auto) local variables, and the function you write will be reentrant.

ocupamos el static para que la semilla se mantenga.

Entonces pasamos como argumentos los static, se definen como aprte de una estructura y es el argumento que se manda. en un create se inicializa y ya se le puede mandar a ran2.


APENDICE 1 !
Funcion ran2 del Numerical Recipes in C!
!
!
#define IM1 2147483563
#define IM2 2147483399
#define AM (1.0/IM1)
#define IMM1 (IM1-1)
#define IA1 40014
#define IA2 40692
#define IQ1 53668
#define IQ2 52774
#define IR1 12211
#define IR2 3791
#define NTAB 32
#define NDIV (1+IMM1/NTAB)
#define EPS 1.2e-7
#define RNMX (1.0-EPS)
!
float ran2(long *idum)
{
int j;
long k;
! static long idum2=123456789;
static long iy=0;
static long iv[NTAB];
float temp;
if (*idum <= 0) {
if (-(*idum) < 1) *idum=1;
else *idum = -(*idum);
idum2=(*idum);
for (j=NTAB+7;j>=0;j--) {
k=(*idum)/IQ1;
*idum=IA1*(*idum-k*IQ1)-k*IR1;
if (*idum < 0) *idum += IM1;
if (j < NTAB) iv[j] = *idum;
}
iy=iv[0];
}
k=(*idum)/IQ1;
*idum=IA1*(*idum-k*IQ1)-k*IR1;
if (*idum < 0) *idum += IM1;
k=idum2/IQ2;
idum2=IA2*(idum2-k*IQ2)-k*IR2;
if (idum2 < 0) idum2 += IM2;
j=iy/NDIV;
iy=iv[j]-idum2;
iv[j] = *idum;
if (iy < 1) iy += IMM1;
if ((temp=AM*iy) > RNMX) return RNMX;
else return temp;
}
#undef IM1
#undef IM2
#undef AM
#undef IMM1
#undef IA1
#undef IA2
#undef IQ1
#undef IQ2
#undef IR1
#undef IR2
#undef NTAB
#undef NDIV
#undef EPS
#undef RNMX
!
!
!
!
APENDICE 2!
Funcion ran3 del Numerical Recipes in C!
!
#define MBIG 1000000000
#define MSEED 161803398
#define MZ 0
#define FAC (1.0/MBIG)
!
float ran3(long *idum)
{
static int inext,inextp;
static long ma[56];
static int iff=0;
long mj,mk;
int i,ii,k;
! if (*idum < 0 || iff == 0) {
iff=1;
mj=MSEED-(*idum < 0 ? -*idum : *idum);
mj %= MBIG;
ma[55]=mj;
mk=1;
for (i=1;i<=54;i++) {
ii=(21*i) % 55;
ma[ii]=mk;
mk=mj-mk;
if (mk < MZ) mk += MBIG;
mj=ma[ii];
}
for (k=1;k<=4;k++)
for (i=1;i<=55;i++) {
ma[i] -= ma[1+(i+30) % 55];
if (ma[i] < MZ) ma[i] += MBIG;
}
inext=0;
inextp=31;
*idum=1;
}
if (++inext == 56) inext=1;
if (++inextp == 56) inextp=1;
mj=ma[inext]-ma[inextp];
if (mj < MZ) mj += MBIG;
ma[inext]=mj;
return mj*FAC;
}
#undef MBIG
#undef MSEED
#undef MZ
#undef FAC