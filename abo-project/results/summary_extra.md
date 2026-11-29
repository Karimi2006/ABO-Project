# Rotated + shifted functions (D=30)
|               |        ABO |       IABO |         PSO |         GWO |        WOA |          HHO |
|:--------------|-----------:|-----------:|------------:|------------:|-----------:|-------------:|
| R1 Ellipsoid  |   8.19e+07 |   7.37e+06 |    1.52e+07 |     7.6e+06 |   1.2e+08  |     2.97e+07 |
| R2 Rosenbrock |   1.49e+06 | 552        | 1800        | 24700       |   1.47e+06 | 71600        |
| R3 Rastrigin  | 173        |  61.3      |  146        |    72.9     | 203        |   175        |
| R4 Ackley     |  12.7      |   2.81     |    2.48     |     5.73    |  13.7      |    10.3      |
| R5 Griewank   |  46.8      |   0.991    |    0.622    |     5.3     |  48.5      |    38.5      |
W/T/L IABO: vs ABO: 5/0/0; vs PSO: 2/2/1; vs GWO: 3/2/0; vs WOA: 5/0/0; vs HHO: 5/0/0

**Rotated**: Friedman chi2=22.14, p=4.92e-04 (n=5); avg ranks: ABO=5.00, IABO=1.40, PSO=2.00, GWO=2.60, WOA=5.80, HHO=4.20
Holm-adjusted Wilcoxon signed-rank vs IABO: ABO: 0.312, PSO: 0.312, GWO: 0.312, WOA: 0.312, HHO: 0.312

# Engineering design problems (penalised objective, 30 runs)
Tension spring (best known 0.012665): ABO: mean 9344.8 ± 2.3e+04, best 0.0127268, IABO: mean 0.012937 ± 0.00034, best 0.012672, PSO: mean 0.012934 ± 0.00035, best 0.0126656, GWO: mean 0.012783 ± 0.00013, best 0.012683, WOA: mean 0.013777 ± 0.0011, best 0.0126658, HHO: mean 0.013554 ± 0.0011, best 0.0126666
Pressure vessel (best known 6059.7143): ABO: mean 8699.8 ± 1.6e+03, best 6374.78, IABO: mean 6116.4 ± 3e+02, best 5885.73, PSO: mean 6196.6 ± 2.8e+02, best 5885.33, GWO: mean 6040.9 ± 3.3e+02, best 5892.11, WOA: mean 10337 ± 3.2e+03, best 6257.83, HHO: mean 7331.4 ± 5.5e+02, best 6428.75
Welded beam (best known 1.724852): ABO: mean 3.6728 ± 1, best 2.37992, IABO: mean 1.7331 ± 0.01, best 1.72518, PSO: mean 1.7343 ± 0.046, best 1.72485, GWO: mean 1.73 ± 0.0028, best 1.72727, WOA: mean 3.8224 ± 2, best 1.81035, HHO: mean 2.5962 ± 0.63, best 1.8962
W/T/L IABO: vs ABO: 3/0/0; vs PSO: 1/2/0; vs GWO: 0/3/0; vs WOA: 3/0/0; vs HHO: 3/0/0
  Tension spring: rank-sum p (IABO vs): ABO: 8.02e-08, PSO: 6.47e-01, GWO: 8.59e-01, WOA: 6.04e-04, HHO: 4.97e-03
  Pressure vessel: rank-sum p (IABO vs): ABO: 1.39e-10, PSO: 4.44e-02, GWO: 2.74e-01, WOA: 8.56e-11, HHO: 1.86e-10
  Welded beam: rank-sum p (IABO vs): ABO: 2.87e-11, PSO: 5.39e-07, GWO: 5.54e-01, WOA: 2.87e-11, HHO: 2.87e-11
Avg ranks over 3 problems (mean value): ABO=5.33, IABO=2.33, PSO=2.67, GWO=1.00, WOA=5.67, HHO=4.00

# Scalability (shifted functions, D = 10/50/100)

## D=10
|     |      ABO |      IABO |         PSO |     GWO |      WOA |    HHO |
|:----|---------:|----------:|------------:|--------:|---------:|-------:|
| F1  |   470    |   0.00369 |    3.54e-11 |  10.4   |   524    |  19.3  |
| F5  | 29200    | 110       | 1910        | 321     | 44000    | 759    |
| F9  |    23.1  |   8.36    |    5.04     |   7.81  |    31.7  |  17    |
| F10 |     8.89 |   0.162   |    1.57e-06 |   1.37  |    11.4  |   4.7  |
| F11 |     4.6  |   0.244   |    0.114    |   0.814 |     5.26 |   5.96 |
| F12 |    14.6  |   0.0119  |    6.88e-13 |   0.652 |    21.9  |   9.6  |
W/T/L IABO: vs ABO: 6/0/0; vs PSO: 1/0/5; vs GWO: 5/1/0; vs WOA: 6/0/0; vs HHO: 6/0/0
avg ranks: ABO=4.83, IABO=2.00, PSO=1.50, GWO=2.67, WOA=5.83, HHO=4.17

## D=50
|     |          ABO |    IABO |       PSO |       GWO |          WOA |      HHO |
|:----|-------------:|--------:|----------:|----------:|-------------:|---------:|
| F1  | 10200        |  141    |     74.7  |   1880    | 10000        |   3510   |
| F5  |     3.45e+06 | 5890    | 657000    | 376000    |     3.78e+06 | 430000   |
| F9  |   355        |   94.2  |    152    |    109    |   370        |    335   |
| F10 |    13.6      |    5.08 |      3.27 |      8.09 |    14.2      |     12.3 |
| F11 |    91.3      |    2.26 |      5.2  |     18.7  |    94.5      |     77   |
| F12 | 37000        |    6.49 |      7.76 |   1050    | 39600        |    120   |
W/T/L IABO: vs ABO: 6/0/0; vs PSO: 4/0/2; vs GWO: 6/0/0; vs WOA: 6/0/0; vs HHO: 6/0/0
avg ranks: ABO=5.17, IABO=1.33, PSO=2.17, GWO=2.83, WOA=5.83, HHO=3.67

## D=100
|     |          ABO |      IABO |         PSO |        GWO |           WOA |          HHO |
|:----|-------------:|----------:|------------:|-----------:|--------------:|-------------:|
| F1  |  24700       |   3660    | 6340        | 7540       |  23700        | 12800        |
| F5  |      9.8e+06 | 576000    |    6.07e+06 |    2.2e+06 |      8.79e+06 |     3.89e+06 |
| F9  |    809       |    301    |  520        |  344       |    862        |   815        |
| F10 |     14.2     |      9.68 |    9.59     |   10.5     |     14.4      |    13.8      |
| F11 |    217       |     31.5  |   40.9      |   69.4     |    217        |   186        |
| F12 | 256000       |    496    |    6.95e+06 | 6590       | 134000        | 10400        |
W/T/L IABO: vs ABO: 6/0/0; vs PSO: 3/3/0; vs GWO: 6/0/0; vs WOA: 6/0/0; vs HHO: 6/0/0
avg ranks: ABO=5.33, IABO=1.17, PSO=3.00, GWO=2.50, WOA=5.17, HHO=3.83

**Scalability pooled (18 instances)**: Friedman chi2=69.59, p=1.25e-13 (n=18); avg ranks: ABO=5.11, IABO=1.50, PSO=2.22, GWO=2.67, WOA=5.61, HHO=3.89
Holm-adjusted Wilcoxon signed-rank vs IABO: ABO: 3.81e-05, PSO: 0.0665, GWO: 3.81e-05, WOA: 3.81e-05, HHO: 3.81e-05

Mean run time (s):
|   dim |   ABO |   IABO |   PSO |   GWO |   WOA |   HHO |
|------:|------:|-------:|------:|------:|------:|------:|
|    10 | 0.025 |  0.044 | 0.027 | 0.044 | 0.101 | 0.223 |
|    50 | 0.057 |  0.089 | 0.064 | 0.099 | 0.145 | 0.279 |
|   100 | 0.092 |  0.137 | 0.106 | 0.156 | 0.174 | 0.301 |

# Parameter sensitivity of IABO (shifted F1,F5,F9,F10,F11,F12; 15,000 evaluations)
pop: values [10, 20, 30, 50, 100]; avg ranks 10:1.33, 20:2.00, 30:2.67, 50:4.00, 100:5.00; Friedman p=0.000272
p: values [0.5, 1.0, 1.5, 2.0, 3.0]; avg ranks 0.5:4.00, 1.0:2.00, 1.5:1.67, 2.0:3.00, 3.0:4.33; Friedman p=0.00976
stag: values [3, 5, 10, 20, 50]; avg ranks 3:2.17, 5:1.83, 10:2.83, 20:3.67, 50:4.50; Friedman p=0.0218
lp: values [0.2, 0.35, 0.5, 0.65, 0.8]; avg ranks 0.2:3.33, 0.35:3.50, 0.5:2.50, 0.65:2.67, 0.8:3.00; Friedman p=0.785

# Ablation of IABO on shifted functions
|     |   IABO (full) |    w/o OBL |   w/o adaptive |   w/o greedy |   w/o Levy |
|:----|--------------:|-----------:|---------------:|-------------:|-----------:|
| F1  |        8.61   |     4.75   |          96.7  |       7.32   |    456     |
| F2  |        1.8    |     1.91   |           8.82 |       1.34   |      5.35  |
| F3  |     1140      |  1030      |        3410    |    1120      |   1940     |
| F4  |        5.77   |     4.73   |          16.8  |       4.62   |      6.79  |
| F5  |      253      |   239      |        6550    |     248      |  37500     |
| F6  |       19.5    |    20.9    |         139    |      22.4    |    673     |
| F7  |        0.0776 |     0.0753 |           0.34 |       0.0748 |      0.133 |
| F8  |    -8480      | -8760      |       -9350    |   -8870      |  -7510     |
| F9  |       40.5    |    40.4    |          42.6  |      46.1    |     44.3   |
| F10 |        2.17   |     2.5    |           6.03 |       2.21   |      5.7   |
| F11 |        0.906  |     0.972  |           2.38 |       0.947  |      5.02  |
| F12 |        3.18   |     2.76   |          11.6  |       2.98   |      3.84  |
| F13 |        3.65   |     4.25   |          46.6  |       2.01   |     95.1   |
avg ranks: IABO (full)=2.38, w/o OBL=2.00, w/o adaptive=4.15, w/o greedy=2.00, w/o Levy=4.46; Friedman chi2=30.40, p=4.06e-06
Holm Wilcoxon full vs variant: w/o OBL: 0.335, w/o adaptive: 0.0403, w/o greedy: 0.335, w/o Levy: 0.000977
POOLED (26 instances) avg ranks: IABO (full)=2.46, w/o OBL=2.33, w/o adaptive=4.42, w/o greedy=2.10, w/o Levy=3.69; Friedman p=8.74e-09; Holm vs full: w/o OBL: 0.619, w/o adaptive: 0.0014, w/o greedy: 0.0693, w/o Levy: 0.000622

# Pooled ranking over all problem instances

**All 31 instances (13 standard + 13 shifted + 5 rotated)**: Friedman chi2=53.67, p=2.45e-10 (n=31); avg ranks: ABO=5.26, IABO=2.24, PSO=3.13, GWO=2.85, WOA=4.32, HHO=3.19
Holm-adjusted Wilcoxon signed-rank vs IABO: ABO: 4.66e-09, PSO: 0.0177, GWO: 0.000328, WOA: 0.00359, HHO: 0.00823
