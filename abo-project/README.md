# IABO: African Buffalo Optimization with adaptive contraction and Lévy escape

Course project (Artificial Intelligence). The repository contains a re-implementation of African Buffalo
Optimization (ABO), IABO (ABO plus four components, described below), PSO, GWO, WOA and HHO, the
experiment scripts, the raw results and the LaTeX source of the report.

## Components of IABO and their origin
- Contraction around the herd best and personal best with time-varying weights: the form follows the encircling move of GWO/WOA.
- Opposition-based initialisation (OBL): from opposition-based learning (Tizhoosh 2005; Rahnamayan et al. 2008).
- Greedy selection.
- Lévy escape for stagnated buffaloes: Lévy flights were already used in ABO by Igiri et al. (CLABO, 2018).
The report evaluates this combination; it does not claim the individual components as new.

## Layout
- `src/benchmarks.py` – functions F1–F13, shifted versions
- `src/algorithms.py` – ABO, IABO, PSO, GWO, WOA, HHO
- `src/reproduction.py` – two readings of ABO's position update (multiply / divide by λ)
- `src/run_experiments.py` – 13 standard + 13 shifted functions (D=30) and ablation on standard functions
- `src/extra_experiments.py` – D=10/50/100, 5 rotated functions, 3 engineering problems, parameter sensitivity, ablation on shifted functions
- `src/analyze.py`, `src/analyze_extra.py` – tests, tables and figures
- `src/make_tex_tables.py`, `src/make_appendix_tables.py` – LaTeX tables
- `results/` – raw results (`*.pkl`), CSV tables, `summary.md`, `summary_extra.md`; `figures/`; `paper/` – LaTeX source and PDF

## Reproduce
```
pip install -r requirements.txt
python src/reproduction.py
python src/run_experiments.py --runs 30     # about 5 min on 2 cores
python src/extra_experiments.py             # about 8 min on 2 cores
python src/analyze.py && python src/analyze_extra.py
python src/make_tex_tables.py && python src/make_appendix_tables.py
cd paper && latexmk -pdf paper.tex
```
Protocol: N=30, 500 iterations (15,000 evaluations), 30 independent runs, fixed seeds.

## Results (mean Friedman ranks, lower is better)
| Suite | IABO | PSO | GWO | WOA | HHO | ABO |
|---|---|---|---|---|---|---|
| 13 standard functions, D=30 | 3.27 | 5.08 | 2.96 | 2.23 | 1.85 | 5.62 |
| 13 shifted functions, D=30 | 1.54 | 1.62 | 2.85 | 5.85 | 4.15 | 5.00 |
| 5 rotated + shifted functions, D=30 | 1.40 | 2.00 | 2.60 | 5.80 | 4.20 | 5.00 |
| 6 shifted functions, D=10 / 50 / 100 | 2.00 / 1.33 / 1.17 | 1.50 / 2.17 / 3.00 | 2.67 / 2.83 / 2.50 | 5.83 / 5.83 / 5.17 | 4.17 / 3.67 / 3.83 | 4.83 / 5.17 / 5.33 |
| 3 engineering problems (mean value) | 2.33 | 2.67 | 1.00 | 5.67 | 4.00 | 5.33 |
| All 31 benchmark instances | 2.24 | 3.13 | 2.85 | 4.32 | 3.19 | 5.26 |

- IABO had a significantly lower mean error than ABO on all 31 benchmark instances (rank-sum, Holm).
- Over the 31 instances the Holm-adjusted signed-rank p-values of IABO against PSO, GWO, WOA, HHO are 0.018, 3e-4, 0.004, 0.008.
- Ablation (26 instances, pooled): removing the adaptive contraction gives Holm p=0.0014, removing the Lévy escape p=0.0006, removing OBL p=0.62, removing greedy selection p=0.069.
- Sensitivity (6 shifted functions): average rank 1.33, 2.00, 2.67, 4.00, 5.00 for N=10, 20, 30, 50, 100.

## Limitations
- ABO parameters (lp1=0.6, lp2=0.4, λ=0.5) were chosen here and not checked against the original papers; the published TSP and numerical results were not reproduced.
- IABO defaults were set after 6-seed trial runs on F1, F5, F8–F12, which are also test functions; the baselines use standard settings and N=30 only.
- No CEC suite; rotated functions only at D=30; scalability on six shifted functions; one budget (15,000 evaluations); static penalty 1e5 for the engineering problems.
- The full texts of the 15 reviewed ABO papers were not read; check every reference (volume, pages, DOI) in Google Scholar or on the publisher site before submission.
