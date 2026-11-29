"""Statistics, tables and figures from results/raw_results.pkl."""
import sys, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from benchmarks import BENCHMARKS

FOPT = {k: v[3] for k, v in BENCHMARKS.items()}; FOPT["F8"] = -418.9829*30
ALGS = ["ABO", "IABO", "PSO", "GWO", "WOA", "HHO"]
res = pickle.load(open("results/raw_results.pkl", "rb"))
df = pd.DataFrame(res, columns=["suite", "func", "alg", "run", "shifted", "val", "curve", "time"])
df["err"] = df.apply(lambda r: max(r.val - FOPT[r.func], 0.0), axis=1)   # error w.r.t. the known optimum
FUNCS = list(BENCHMARKS)

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, idx in enumerate(o):
        run = max(run, (m-i)*p[idx]); adj[idx] = min(run, 1.0)
    return adj

def fmt(x): return f"{x:.2e}" if (x != 0 and (abs(x) < 1e-2 or abs(x) >= 1e4)) else f"{x:.3g}" if x != 0 else "0"

out = open("results/summary.md", "w")
def w(s=""): print(s); out.write(s+"\n")

for shifted, tag in ((False, "standard"), (True, "shifted")):
    d = df[(df.suite == "main") & (df.shifted == shifted)]
    w(f"\n## Main experiment - {tag} functions (D=30, pop=30, 500 it, 30 runs)\n")
    rows, meanerr = [], {}
    for fn in FUNCS:
        r = {"F": fn}
        for a in ALGS:
            e = d[(d.func == fn) & (d.alg == a)].err.values
            r[a] = f"{fmt(e.mean())} ± {fmt(e.std(ddof=1))}"
            meanerr.setdefault(a, []).append(e.mean())
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(f"results/table_mean_std_{tag}.csv", index=False)
    w(T.to_markdown(index=False))
    # --- rank-sum tests IABO vs each baseline (Holm-corrected within function) ---
    prow, sym_count = [], {a: [0, 0, 0] for a in ALGS if a != "IABO"}
    for fn in FUNCS:
        x = d[(d.func == fn) & (d.alg == "IABO")].err.values; r = {"F": fn}; ps, names = [], []
        for a in ALGS:
            if a == "IABO": continue
            y = d[(d.func == fn) & (d.alg == a)].err.values
            if np.allclose(x, y): p = 1.0
            else: p = stats.ranksums(x, y).pvalue
            ps.append(p); names.append((a, x.mean(), y.mean()))
        adj = holm(ps)
        for (a, mx, my), pa in zip(names, adj):
            sig = pa < 0.05
            s = "≈" if not sig else ("+" if mx < my else "−")   # + : IABO significantly better
            sym_count[a][{"+": 0, "≈": 1, "−": 2}[s]] += 1
            r[a] = f"{pa:.2e} ({s})"
        prow.append(r)
    P = pd.DataFrame(prow); P.to_csv(f"results/table_ranksum_{tag}.csv", index=False)
    w(f"\nWilcoxon rank-sum p-values (Holm-adjusted), IABO vs. baseline; (+) IABO better, (−) worse, (≈) no sig. difference\n")
    w(P.to_markdown(index=False))
    w("\nW/T/L of IABO (better / equal / worse):  " + ";  ".join(f"vs {a}: {v[0]}/{v[1]}/{v[2]}" for a, v in sym_count.items()))
    # --- Friedman + average ranks + post-hoc signed-rank with IABO as control ---
    M = np.array([meanerr[a] for a in ALGS]).T                      # (functions, algs)
    ranks = np.apply_along_axis(stats.rankdata, 1, M); avg = ranks.mean(0)
    chi, pf = stats.friedmanchisquare(*[M[:, i] for i in range(len(ALGS))])
    w(f"\nFriedman test over {len(FUNCS)} functions: chi2={chi:.2f}, p={pf:.2e}")
    w("Average ranks (lower = better): " + ", ".join(f"{a}={v:.2f}" for a, v in zip(ALGS, avg)))
    pw = []
    for i, a in enumerate(ALGS):
        if a == "IABO": continue
        diff = M[:, ALGS.index("IABO")] - M[:, i]
        pw.append((a, 1.0 if np.allclose(diff, 0) else stats.wilcoxon(M[:, ALGS.index("IABO")], M[:, i]).pvalue))
    adj = holm([p for _, p in pw])
    w("Post-hoc Wilcoxon signed-rank (control = IABO, Holm): " + ", ".join(f"{a}: p={p:.3g}" for (a, _), p in zip(pw, adj)))
    pd.DataFrame({"alg": ALGS, "avg_rank": avg}).to_csv(f"results/friedman_ranks_{tag}.csv", index=False)

# ---------------- run time ----------------
d = df[(df.suite == "main") & (~df.shifted)]
rt = d.groupby("alg").time.mean().reindex(ALGS)
w("\n## Mean run time per run (s, standard functions)\n"); w(rt.to_frame("seconds").round(3).to_markdown())

# ---------------- ablation ----------------
ab = df[df.suite == "ablation"]
order = ["IABO (full)", "w/o OBL", "w/o adaptive", "w/o greedy", "w/o Levy"]
A = pd.DataFrame({v: [ab[(ab.func == fn) & (ab.alg == v)].err.mean() for fn in FUNCS] for v in order}, index=FUNCS)
rk = pd.Series(np.apply_along_axis(stats.rankdata, 1, A.values).mean(0), index=A.columns)
w("\n## Ablation study (mean error, 30 runs)\n"); w(A.map(fmt).to_markdown())
w("\nAverage rank: " + ", ".join(f"{k}={v:.2f}" for k, v in rk.items()))
A.to_csv("results/ablation_mean.csv")
chi, pf = stats.friedmanchisquare(*[A[c].values for c in A.columns])
w(f"Friedman over ablation variants: chi2={chi:.2f}, p={pf:.3g}")
pp = []
for c in order[1:]:
    diff = A[order[0]].values - A[c].values
    pp.append(1.0 if np.allclose(diff, 0) else stats.wilcoxon(A[order[0]].values, A[c].values).pvalue)
w("Wilcoxon signed-rank, full IABO vs variant (Holm): " + ", ".join(f"{c}: p={p:.3g}" for c, p in zip(order[1:], holm(pp))))

# ---------------- figures ----------------
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3})
colors = dict(zip(ALGS, ["#7f7f7f", "#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]))
sel = ["F1", "F5", "F8", "F9", "F10", "F12"]
for shifted, tag in ((False, "standard"), (True, "shifted")):
    d = df[(df.suite == "main") & (df.shifted == shifted)]
    fig, ax = plt.subplots(2, 3, figsize=(11, 6))
    for a_, fn in zip(ax.ravel(), sel):
        for a in ALGS:
            C = np.vstack(d[(d.func == fn) & (d.alg == a)].curve.values) - (FOPT[fn] if not shifted or True else 0)
            a_.semilogy(np.maximum(np.median(C, 0), 1e-20), label=a, color=colors[a], lw=1.5 if a == "IABO" else 1)
        a_.set_title(fn); a_.set_xlabel("iteration"); a_.set_ylabel("median error")
    ax[0, 0].legend(ncol=2, fontsize=8); fig.tight_layout()
    fig.savefig(f"figures/convergence_{tag}.png", dpi=200); fig.savefig(f"figures/convergence_{tag}.pdf"); plt.close(fig)
    fig, ax = plt.subplots(2, 3, figsize=(11, 6))
    for a_, fn in zip(ax.ravel(), sel):
        data = [np.maximum(d[(d.func == fn) & (d.alg == a)].err.values, 1e-20) for a in ALGS]
        a_.boxplot(data, tick_labels=ALGS); a_.set_yscale("log"); a_.set_title(fn); a_.set_ylabel("final error")
    fig.tight_layout(); fig.savefig(f"figures/boxplot_{tag}.png", dpi=200); fig.savefig(f"figures/boxplot_{tag}.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.bar(range(len(order)), rk.values, color=["#d62728"]+["#999999"]*4); ax.set_xticks(range(len(order)))
ax.set_xticklabels(order, rotation=20); ax.set_ylabel("average rank (lower = better)"); fig.tight_layout()
fig.savefig("figures/ablation_rank.png", dpi=200); fig.savefig("figures/ablation_rank.pdf"); plt.close(fig)
out.close()
