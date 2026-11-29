"""Run all experiments. Usage: python src/run_experiments.py [--runs 30]
Outputs raw results to results/raw_*.npz (final values, curves, run times)."""
import sys, time, argparse, itertools
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from benchmarks import BENCHMARKS, make_problem
from algorithms import ALGORITHMS, iabo, abo

DIM, POP, ITERS = 30, 30, 500
ABLATION = {   # name -> IABO flags
    "IABO (full)":   dict(),
    "w/o OBL":       dict(obl=False),
    "w/o adaptive":  dict(adapt=False),
    "w/o greedy":    dict(greedy=False),
    "w/o Levy":      dict(lev=False),
}

def one_job(args):
    suite, fname, alg, run, shifted = args
    seed = sum(ord(c) for c in fname)*1000 + run   # deterministic; identical seed stream for every algorithm
    np.random.seed(seed)                           # noisy F7 uses the global RNG
    rng = np.random.default_rng(seed*7919 + 13)
    f, lb, ub = make_problem(fname, DIM, shifted=shifted, seed=3)       # fixed shift vector (same for all algorithms/runs)
    t0 = time.perf_counter()
    if suite == "main":
        val, curve = ALGORITHMS[alg](f, DIM, lb, ub, POP, ITERS, rng)
    else:
        val, curve = iabo(f, DIM, lb, ub, POP, ITERS, rng, **ABLATION[alg])
    return (suite, fname, alg, run, shifted, val, curve, time.perf_counter() - t0)

def main(runs):
    jobs = []
    for shifted in (False, True):
        for fn in BENCHMARKS:
            for alg in ALGORITHMS:
                jobs += [("main", fn, alg, r, shifted) for r in range(runs)]
    for fn in BENCHMARKS:
        for alg in ABLATION:
            jobs += [("ablation", fn, alg, r, False) for r in range(runs)]
    print(f"{len(jobs)} jobs", flush=True)
    t0 = time.time()
    with Pool(2) as p:
        res = p.map(one_job, jobs, chunksize=20)
    print(f"done in {time.time()-t0:.0f}s", flush=True)
    import pickle
    pickle.dump(res, open("results/raw_results.pkl", "wb"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", type=int, default=30)
    main(ap.parse_args().runs)
