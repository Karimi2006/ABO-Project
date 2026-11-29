"""LaTeX tables with median, best and worst error and the full rank-sum p-values (appendix)."""
import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from benchmarks import BENCHMARKS
ALGS = ["ABO", "IABO", "PSO", "GWO", "WOA", "HHO"]; FN = list(BENCHMARKS)
FOPT = {k: v[3] for k, v in BENCHMARKS.items()}
df = pd.DataFrame(pickle.load(open("results/raw_results.pkl", "rb")), columns=["suite", "func", "alg", "run", "shifted", "val", "curve", "time"])
df["err"] = [max(v - FOPT[f], 0.0) for f, v in zip(df.func, df.val)]
def tex(x):
    if x == 0: return "0"
    s = f"{x:.2e}" if (abs(x) < 1e-2 or abs(x) >= 1e4) else f"{x:.3g}"
    if "e" in s: m, e = s.split("e"); return f"{m}e{int(e)}"
    return s
def write(path, rows, header, spec):
    L = [r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"] + [" & ".join(r) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(L))
for sh, tag in ((False, "standard"), (True, "shifted")):
    d = df[(df.suite == "main") & (df.shifted == sh)]
    for name, fn in (("median", np.median), ("best", np.min), ("worst", np.max)):
        rows = []
        for f in FN:
            v = [fn(d[(d.func == f) & (d.alg == a)].err.values) for a in ALGS]; b = int(np.argmin(v))
            rows.append([f] + [(r"\textbf{%s}" if i == b else "%s") % tex(x) for i, x in enumerate(v)])
        write(f"paper/table_{name}_{tag}.tex", rows, ["F"] + ALGS, "l" + "c"*6)
    P = pd.read_csv(f"results/table_ranksum_{tag}.csv", dtype=str)
    rows = []
    for _, r in P.iterrows():
        row = [r["F"]]
        for a in ["ABO", "PSO", "GWO", "WOA", "HHO"]:
            p, s = r[a].split(" "); p = float(p); s = s.strip("()").replace("−", "$-$").replace("≈", r"$\approx$")
            row.append(f"{tex(p)} ({s})")
        rows.append(row)
    write(f"paper/table_pvals_{tag}.tex", rows, ["F", "ABO", "PSO", "GWO", "WOA", "HHO"], "l" + "c"*5)
# runtime table on main suite
rt = df[(df.suite == "main") & (~df.shifted)].groupby("alg").time.mean().reindex(ALGS)
write("paper/table_runtime.tex", [["Mean run time (s), $D=30$"] + [f"{x:.3f}" for x in rt]], [""] + ALGS, "l" + "c"*6)
