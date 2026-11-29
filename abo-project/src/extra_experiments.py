"""Additional experiments: scalability, rotated functions, engineering design problems,
parameter sensitivity of IABO, and ablation on shifted functions.  Output: results/raw_extra.pkl"""
import sys, time, pickle, functools
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from benchmarks import BENCHMARKS, make_problem, f1, f5, f9, f10, f11
from algorithms import ALGORITHMS, iabo

BUDGET = 15000
ABL = {"IABO (full)": {}, "w/o OBL": dict(obl=False), "w/o adaptive": dict(adapt=False),
       "w/o greedy": dict(greedy=False), "w/o Levy": dict(lev=False)}
SCAL_F = ["F1", "F5", "F9", "F10", "F11", "F12"]

# ---- rotated + shifted functions (D=30) ----
@functools.lru_cache(None)
def rot(D):
    Q, R = np.linalg.qr(np.random.default_rng(11).normal(size=(D, D)))
    return Q*np.sign(np.diag(R))
def ellipsoid(Z): D = Z.shape[1]; return np.sum(10**(6*np.arange(D)/(D-1))*Z**2, 1)
ROT = {"R1 Ellipsoid": (ellipsoid, 100, 0), "R2 Rosenbrock": (lambda Z: f5(Z+1), 30, 0),
       "R3 Rastrigin": (f9, 5.12, 0), "R4 Ackley": (f10, 32, 0), "R5 Griewank": (f11, 600, 0)}
def make_rot(name, D=30):
    f, b, _ = ROT[name]; o = 0.3*np.random.default_rng(3).uniform(-b, b, D); R = rot(D)
    return (lambda X: f((X - o) @ R.T)), -b, b

# ---- engineering problems (static penalty) ----
PEN = 1e5   # static penalty on constraint violations normalised to O(1)
def _pen(g): return PEN*np.sum(np.maximum(g, 0), 1)
def spring(X):
    d, D, N = X[:, 0], X[:, 1], X[:, 2]
    g = np.stack([1 - D**3*N/(71785*d**4), (4*D**2 - d*D)/(12566*(D*d**3 - d**4)) + 1/(5108*d**2) - 1,
                  1 - 140.45*d/(D**2*N), (D + d)/1.5 - 1], 1)
    return (N + 2)*D*d**2 + _pen(g)
def vessel(X):
    Ts, Th, R, L = X.T
    g = np.stack([(-Ts + 0.0193*R), (-Th + 0.00954*R), (-np.pi*R**2*L - 4/3*np.pi*R**3 + 1296000)/1296000, (L - 240)/240], 1)
    return 0.6224*Ts*R*L + 1.7781*Th*R**2 + 3.1661*Ts**2*L + 19.84*Ts**2*R + _pen(g)
def beam(X):
    h, l, t, b = X.T; P, L, E, G = 6000., 14., 30e6, 12e6
    tp = P/(np.sqrt(2)*h*l); M = P*(L + l/2); Rr = np.sqrt(l**2/4 + ((h + t)/2)**2)
    J = 2*(np.sqrt(2)*h*l*(l**2/12 + ((h + t)/2)**2)); tpp = M*Rr/J
    tau = np.sqrt(tp**2 + 2*tp*tpp*l/(2*Rr) + tpp**2); sig = 6*P*L/(b*t**2); dl = 4*P*L**3/(E*t**3*b)
    Pc = 4.013*E*np.sqrt(t**2*b**6/36)/L**2*(1 - t/(2*L)*np.sqrt(E/(4*G)))
    g = np.stack([tau/13600 - 1, sig/30000 - 1, h - b, (0.10471*h**2 + 0.04811*t*b*(14 + l) - 5)/5,
                  0.125 - h, dl/0.25 - 1, 1 - Pc/P], 1)
    return 1.10471*h**2*l + 0.04811*t*b*(14 + l) + _pen(g)
ENG = {"Tension spring": (spring, [0.05, 0.25, 2.], [2., 1.3, 15.], 0.012665),
       "Pressure vessel": (vessel, [0.0625, 0.0625, 10., 10.], [6.1875, 6.1875, 200., 200.], 6059.7143),
       "Welded beam": (beam, [0.1, 0.1, 0.1, 0.1], [2., 10., 10., 2.], 1.724852)}

def job(a):
    suite, fn, alg, par, run = a
    seed = sum(ord(c) for c in fn)*1000 + run
    np.random.seed(seed); rng = np.random.default_rng(seed*7919 + 13)
    pop, iters, dim = 30, 500, 30
    t0 = time.perf_counter()
    if suite == "scal":
        dim = par; f, lb, ub = make_problem(fn, dim, shifted=True, seed=3)
        v, c = ALGORITHMS[alg](f, dim, lb, ub, pop, iters, rng)
    elif suite == "rot":
        f, lb, ub = make_rot(fn); v, c = ALGORITHMS[alg](f, dim, lb, ub, pop, iters, rng)
    elif suite == "eng":
        f, lb, ub, _ = ENG[fn]; lb, ub = np.array(lb), np.array(ub)
        v, c = ALGORITHMS[alg](f, len(lb), lb, ub, pop, iters, rng)
    elif suite == "sens":
        name, val = par; f, lb, ub = make_problem(fn, 30, shifted=True, seed=3)
        kw = {}; pp = pop
        if name == "pop": pp = val
        elif name == "p": kw["p"] = val
        elif name == "stag": kw["stag_limit"] = val
        elif name == "lp": kw["lp_start"] = val; kw["lp_end"] = min(0.95, val + 0.4)
        v, c = iabo(f, 30, lb, ub, pp, BUDGET//pp, rng, **kw)
    elif suite == "abl_sh":
        f, lb, ub = make_problem(fn, 30, shifted=True, seed=3); v, c = iabo(f, 30, lb, ub, pop, iters, rng, **ABL[alg])
    return (suite, fn, alg, par, run, v, c, time.perf_counter() - t0)

if __name__ == "__main__":
    A = list(ALGORITHMS); R = range(30); jobs = []
    jobs += [("rot", f, a, 30, r) for f in ROT for a in A for r in R]
    jobs += [("eng", f, a, 0, r) for f in ENG for a in A for r in R]
    jobs += [("abl_sh", f, a, 0, r) for f in BENCHMARKS for a in ABL for r in R]
    grid = {"pop": [10, 20, 30, 50, 100], "p": [0.5, 1.0, 1.5, 2.0, 3.0], "stag": [3, 5, 10, 20, 50], "lp": [0.2, 0.35, 0.5, 0.65, 0.8]}
    jobs += [("sens", f, "IABO", (n, v), r) for f in SCAL_F for n, vs in grid.items() for v in vs for r in R]
    jobs += [("scal", f, a, d, r) for d in (10, 50, 100) for f in SCAL_F for a in A for r in R]
    print(len(jobs), "jobs", flush=True); t0 = time.time()
    with Pool(2) as p: res = p.map(job, jobs, chunksize=10)
    pickle.dump(res, open("results/raw_extra.pkl", "wb")); print("done", time.time() - t0, flush=True)
