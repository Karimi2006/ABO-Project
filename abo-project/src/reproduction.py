"""Step 2 - behaviour of the original ABO. Tests both readings of the w-update (multiply / divide by lambda)
and a few learning-parameter settings on three benchmark functions (30 independent runs each)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from benchmarks import make_problem
from algorithms import abo

rows = []
settings = {"lam=0.5 multiply (lp1=.6,lp2=.4)": dict(div=False, lam=0.5, lp1=.6, lp2=.4),
            "lam=0.5 divide   (lp1=.6,lp2=.4)": dict(div=True, lam=0.5, lp1=.6, lp2=.4),
            "lam=0.7 multiply (lp1=.7,lp2=.5)": dict(div=False, lam=0.7, lp1=.7, lp2=.5),
            "lam=0.3 multiply (lp1=.7,lp2=.5)": dict(div=False, lam=0.3, lp1=.7, lp2=.5)}
for fn in ["F1", "F9", "F10"]:
    for name, kw in settings.items():
        f, lb, ub = make_problem(fn, 30)
        v = [abo(f, 30, lb, ub, 30, 500, np.random.default_rng(r), **kw)[0] for r in range(30)]
        rows.append(dict(function=fn, setting=name, mean=np.mean(v), std=np.std(v), best=np.min(v)))
df = pd.DataFrame(rows); df.to_csv("results/abo_reproduction.csv", index=False)
print(df.to_string(index=False, float_format=lambda x: f"{x:.3e}"))
