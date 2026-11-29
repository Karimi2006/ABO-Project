"""Tables, statistics and figures for the additional experiments (+ pooled ranking over all benchmark suites)."""
import sys, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from benchmarks import BENCHMARKS
from extra_experiments import ENG

ALGS = ["ABO", "IABO", "PSO", "GWO", "WOA", "HHO"]
ex = pd.DataFrame(pickle.load(open("results/raw_extra.pkl", "rb")), columns=["suite", "func", "alg", "par", "run", "val", "curve", "time"])
mn = pd.DataFrame(pickle.load(open("results/raw_results.pkl", "rb")), columns=["suite", "func", "alg", "run", "shifted", "val", "curve", "time"])
FOPT = {k: v[3] for k, v in BENCHMARKS.items()}
mn["err"] = [max(v - FOPT[f], 0.0) for f, v in zip(mn.func, mn.val)]
out = open("results/summary_extra.md", "w")
def w(s=""): print(s); out.write(s + "\n")

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, idx in enumerate(o): run = max(run, (m - i)*p[idx]); adj[idx] = min(run, 1.0)
    return adj
def fmt(x):
    if x == 0: return "0"
    return f"{x:.2e}" if (abs(x) < 1e-2 or abs(x) >= 1e4) else f"{x:.3g}"
def tex(x):
    s = fmt(x)
    if "e" in s: m, e = s.split("e"); return f"{m}e{int(e)}"
    return s
def ranksum_wtl(d, key, ctrl="IABO", algs=ALGS, col="val"):
    """per instance: Holm-adjusted rank-sum of control vs. each other alg; returns W/T/L counts"""
    cnt = {a: [0, 0, 0] for a in algs if a != ctrl}
    for k in key:
        x = d[(d.key == k) & (d.alg == ctrl)][col].values; ps = []; mm = []
        for a in algs:
            if a == ctrl: continue
            y = d[(d.key == k) & (d.alg == a)][col].values
            ps.append(1.0 if np.allclose(x, y) else stats.ranksums(x, y).pvalue); mm.append((a, x.mean(), y.mean()))
        for (a, mx, my), p in zip(mm, holm(ps)):
            cnt[a][0 if (p < .05 and mx < my) else 2 if (p < .05 and mx > my) else 1] += 1
    return cnt
def friedman_block(M, algs, ctrl="IABO"):
    ranks = np.apply_along_axis(stats.rankdata, 1, M); avg = ranks.mean(0)
    chi, p = stats.friedmanchisquare(*[M[:, i] for i in range(M.shape[1])]); ci = algs.index(ctrl); pw = []
    for i, a in enumerate(algs):
        if a == ctrl: continue
        pw.append(1.0 if np.allclose(M[:, ci], M[:, i]) else stats.wilcoxon(M[:, ci], M[:, i]).pvalue)
    return avg, chi, p, dict(zip([a for a in algs if a != ctrl], holm(pw)))
def report(title, M, algs, ctrl="IABO"):
    avg, chi, p, pw = friedman_block(M, algs, ctrl)
    w(f"\n**{title}**: Friedman chi2={chi:.2f}, p={p:.2e} (n={M.shape[0]}); avg ranks: " + ", ".join(f"{a}={r:.2f}" for a, r in zip(algs, avg)))
    w("Holm-adjusted Wilcoxon signed-rank vs " + ctrl + ": " + ", ".join(f"{a}: {q:.3g}" for a, q in pw.items()))
    return avg
def table_tex(path, rows, header, colspec):
    L = [r"\begin{tabular}{" + colspec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows: L.append(" & ".join(r) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]; open(path, "w").write("\n".join(L))
def mean_std_row(label, d, algs, col="val"):
    ms = [(d[d.alg == a][col].mean(), d[d.alg == a][col].std(ddof=1)) for a in algs]; b = int(np.argmin([m for m, _ in ms]))
    return [label] + [(r"\textbf{%s}" if i == b else "%s") % f"{tex(m)} ({tex(s)})" for i, (m, s) in enumerate(ms)], ms

# ------------------------------ rotated -----------------------------------------------------
w("# Rotated + shifted functions (D=30)")
rot = ex[ex.suite == "rot"].copy(); rot["key"] = rot.func; rows = []; M = []
for f in sorted(rot.func.unique()):
    r, ms = mean_std_row(f, rot[rot.func == f], ALGS); rows.append(r); M.append([m for m, _ in ms])
table_tex("paper/table_rot.tex", rows, ["Function"] + ALGS, "l" + "c"*6); M = np.array(M)
w(pd.DataFrame(M, index=sorted(rot.func.unique()), columns=ALGS).map(fmt).to_markdown())
cnt = ranksum_wtl(rot, sorted(rot.func.unique())); w("W/T/L IABO: " + "; ".join(f"vs {a}: {v[0]}/{v[1]}/{v[2]}" for a, v in cnt.items()))
rot_avg = report("Rotated", M, ALGS); ROT_WTL = cnt

# ------------------------------ engineering --------------------------------------------------
w("\n# Engineering design problems (penalised objective, 30 runs)")
eng = ex[ex.suite == "eng"].copy(); eng["key"] = eng.func; rows = []; M = []; ENG_STATS = []
for f in ENG:
    d = eng[eng.func == f]
    for stt, fn_ in (("Best", np.min), ("Mean", np.mean), ("Worst", np.max), ("Std", lambda v: np.std(v, ddof=1))):
        vals = [fn_(d[d.alg == a].val.values) for a in ALGS]
        b = int(np.argmin(vals)) if stt != "Std" else int(np.argmin(vals))
        rows.append([f if stt == "Best" else "", stt] + [(r"\textbf{%s}" if i == b else "%s") % tex(v) for i, v in enumerate(vals)])
    M.append([d[d.alg == a].val.mean() for a in ALGS])
    w(f"{f} (best known {ENG[f][3]}): " + ", ".join(f"{a}: mean {d[d.alg == a].val.mean():.5g} ± {d[d.alg == a].val.std(ddof=1):.2g}, best {d[d.alg == a].val.min():.6g}" for a in ALGS))
table_tex("paper/table_eng.tex", rows, ["Problem", "Stat"] + ALGS, "ll" + "c"*6); M = np.array(M)
cnt = ranksum_wtl(eng, list(ENG)); w("W/T/L IABO: " + "; ".join(f"vs {a}: {v[0]}/{v[1]}/{v[2]}" for a, v in cnt.items())); ENG_WTL = cnt
for f in ENG:
    d = eng[eng.func == f]; x = d[d.alg == "IABO"].val.values
    w(f"  {f}: rank-sum p (IABO vs): " + ", ".join(f"{a}: {stats.ranksums(x, d[d.alg == a].val.values).pvalue:.2e}" for a in ALGS if a != "IABO"))
ranks = np.apply_along_axis(stats.rankdata, 1, M); w("Avg ranks over 3 problems (mean value): " + ", ".join(f"{a}={r:.2f}" for a, r in zip(ALGS, ranks.mean(0))))

# ------------------------------ scalability --------------------------------------------------
w("\n# Scalability (shifted functions, D = 10/50/100)")
sc = ex[ex.suite == "scal"].copy(); sc["dim"] = sc.par; SF = ["F1", "F5", "F9", "F10", "F11", "F12"]
Mall = []; avg_by_dim = {}; wtl_by_dim = {}
for D in (10, 50, 100):
    d = sc[sc.dim == D].copy(); d["key"] = d.func; rows = []; M = []
    for f in SF:
        r, ms = mean_std_row(f, d[d.func == f], ALGS); rows.append(r); M.append([m for m, _ in ms])
    table_tex(f"paper/table_scal_{D}.tex", rows, ["Function"] + ALGS, "l" + "c"*6); M = np.array(M); Mall.append(M)
    w(f"\n## D={D}"); w(pd.DataFrame(M, index=SF, columns=ALGS).map(fmt).to_markdown())
    wtl_by_dim[D] = ranksum_wtl(d, SF); w("W/T/L IABO: " + "; ".join(f"vs {a}: {v[0]}/{v[1]}/{v[2]}" for a, v in wtl_by_dim[D].items()))
    avg_by_dim[D] = np.apply_along_axis(stats.rankdata, 1, M).mean(0); w("avg ranks: " + ", ".join(f"{a}={r:.2f}" for a, r in zip(ALGS, avg_by_dim[D])))
Mall = np.vstack(Mall); scal_avg = report("Scalability pooled (18 instances)", Mall, ALGS)
# time growth
tt = sc.groupby(["dim", "alg"]).time.mean().unstack()[ALGS]; w("\nMean run time (s):"); w(tt.round(3).to_markdown()); tt.to_csv("results/scal_time.csv")
rows = [[str(D)] + [f"{avg_by_dim[D][i]:.2f}" for i in range(6)] for D in (10, 50, 100)]
table_tex("paper/table_scal_rank.tex", rows, ["D"] + ALGS, "l" + "c"*6)
rows = [[str(D)] + [f"{tt.loc[D, a]:.2f}" for a in ALGS] for D in (10, 50, 100)]
table_tex("paper/table_scal_time.tex", rows, ["D"] + ALGS, "l" + "c"*6)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2)); colors = dict(zip(ALGS, ["#7f7f7f", "#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]))
for i, a in enumerate(ALGS): ax[0].plot([10, 50, 100], [avg_by_dim[D][i] for D in (10, 50, 100)], "o-", label=a, color=colors[a], lw=2 if a == "IABO" else 1)
ax[0].set_xlabel("dimension D"); ax[0].set_ylabel("average rank (lower = better)"); ax[0].legend(fontsize=7, ncol=2); ax[0].grid(alpha=.3)
for a in ALGS: ax[1].plot([10, 50, 100], tt[a].values, "o-", label=a, color=colors[a], lw=2 if a == "IABO" else 1)
ax[1].set_xlabel("dimension D"); ax[1].set_ylabel("run time (s)"); ax[1].grid(alpha=.3); fig.tight_layout()
fig.savefig("figures/scalability.pdf"); fig.savefig("figures/scalability.png", dpi=200); plt.close(fig)

# ------------------------------ sensitivity ---------------------------------------------------
w("\n# Parameter sensitivity of IABO (shifted F1,F5,F9,F10,F11,F12; 15,000 evaluations)")
se = ex[ex.suite == "sens"].copy(); se["name"] = se.par.map(lambda t: t[0]); se["pv"] = se.par.map(lambda t: t[1])
names = {"pop": ("Population size $N$", [10, 20, 30, 50, 100], 30), "p": ("Decay exponent $p$", [0.5, 1.0, 1.5, 2.0, 3.0], 1.5),
         "stag": ("Stagnation limit", [3, 5, 10, 20, 50], 10), "lp": (r"Initial herd weight $lp_1(0)$", [0.2, 0.35, 0.5, 0.65, 0.8], 0.5)}
fig, ax = plt.subplots(1, 4, figsize=(12, 3)); rows = []
for k, (a_, (lab, vals, dflt)) in zip(ax, names.items()):
    d = se[se.name == a_]; M = np.array([[d[(d.func == f) & (d.pv == v)].val.mean() for v in vals] for f in SF])
    ranks = np.apply_along_axis(stats.rankdata, 1, M); avg = ranks.mean(0); chi, p = stats.friedmanchisquare(*[M[:, i] for i in range(len(vals))])
    w(f"{a_}: values {vals}; avg ranks " + ", ".join(f"{v}:{r:.2f}" for v, r in zip(vals, avg)) + f"; Friedman p={p:.3g}")
    rows.append([lab] + [f"{r:.2f}" + ("*" if v == dflt else "") for v, r in zip(vals, avg)] + [f"{p:.3f}"])
    for fi, f in enumerate(SF): k.plot(range(len(vals)), np.log10(M[fi] + 1e-20) - np.log10(M[fi, vals.index(dflt)] + 1e-20), "o-", lw=1, label=f)
    k.set_xticks(range(len(vals))); k.set_xticklabels([str(v) for v in vals], fontsize=8); k.set_xlabel(lab.replace("$", "")); k.axhline(0, color="k", lw=.5); k.grid(alpha=.3)
ax[0].set_ylabel("log10(mean error / error at default)"); ax[0].legend(fontsize=6, ncol=2); fig.tight_layout()
fig.savefig("figures/sensitivity.pdf"); fig.savefig("figures/sensitivity.png", dpi=200); plt.close(fig)
table_tex("paper/table_sens.tex", rows, ["Parameter", "v1", "v2", "v3", "v4", "v5", "Friedman $p$"], "lccccc c".replace(" ", ""))
pickle.dump(names, open("results/sens_names.pkl", "wb"))

# ------------------------------ ablation on shifted -------------------------------------------
w("\n# Ablation of IABO on shifted functions")
ab = ex[ex.suite == "abl_sh"]; order = ["IABO (full)", "w/o OBL", "w/o adaptive", "w/o greedy", "w/o Levy"]; FN = list(BENCHMARKS)
A = pd.DataFrame({v: [ab[(ab.func == f) & (ab.alg == v)].val.mean() for f in FN] for v in order}, index=FN)
w(A.map(fmt).to_markdown()); A.to_csv("results/ablation_shifted_mean.csv")
rows = [[f] + [(r"\textbf{%s}" if i == int(np.argmin(A.loc[f].values)) else "%s") % tex(v) for i, v in enumerate(A.loc[f].values)] for f in FN]
table_tex("paper/table_abl_sh.tex", rows, ["F"] + order, "l" + "c"*5)
avg = np.apply_along_axis(stats.rankdata, 1, A.values).mean(0); chi, p = stats.friedmanchisquare(*[A[c].values for c in order])
w("avg ranks: " + ", ".join(f"{c}={r:.2f}" for c, r in zip(order, avg)) + f"; Friedman chi2={chi:.2f}, p={p:.3g}")
pp = [stats.wilcoxon(A[order[0]].values, A[c].values).pvalue for c in order[1:]]
w("Holm Wilcoxon full vs variant: " + ", ".join(f"{c}: {q:.3g}" for c, q in zip(order[1:], holm(pp))))
ABL_SH = (avg, p, dict(zip(order[1:], holm(pp))))
# standard ablation (from first experiment) pooled with shifted
A0 = pd.read_csv("results/ablation_mean.csv", index_col=0)
Ap = pd.concat([A0, A]); avg2 = np.apply_along_axis(stats.rankdata, 1, Ap.values).mean(0); chi2, p2 = stats.friedmanchisquare(*[Ap[c].values for c in order])
pp2 = [stats.wilcoxon(Ap[order[0]].values, Ap[c].values).pvalue for c in order[1:]]
w("POOLED (26 instances) avg ranks: " + ", ".join(f"{c}={r:.2f}" for c, r in zip(order, avg2)) + f"; Friedman p={p2:.3g}; Holm vs full: " + ", ".join(f"{c}: {q:.3g}" for c, q in zip(order[1:], holm(pp2))))
fig, ax = plt.subplots(figsize=(6.5, 3.2)); x = np.arange(5); ax.bar(x - .2, np.apply_along_axis(stats.rankdata, 1, A0.values).mean(0), .4, label="standard"); ax.bar(x + .2, avg, .4, label="shifted")
ax.set_xticks(x); ax.set_xticklabels(order, rotation=15, fontsize=8); ax.set_ylabel("average rank (lower = better)"); ax.legend(); fig.tight_layout()
fig.savefig("figures/ablation_both.pdf"); fig.savefig("figures/ablation_both.png", dpi=200); plt.close(fig)

# ------------------------------ pooled ranking over all suites --------------------------------
w("\n# Pooled ranking over all problem instances")
cols = []; 
for sh in (False, True):
    d = mn[(mn.suite == "main") & (mn.shifted == sh)]
    for f in FN: cols.append([d[(d.func == f) & (d.alg == a)].err.mean() for a in ALGS])
for f in sorted(rot.func.unique()): cols.append([rot[(rot.func == f) & (rot.alg == a)].val.mean() for a in ALGS])
P = np.array(cols); pavg = report(f"All {len(P)} instances (13 standard + 13 shifted + 5 rotated)", P, ALGS)
pd.DataFrame({"alg": ALGS, "avg_rank": pavg}).to_csv("results/pooled_ranks.csv", index=False)
# critical difference style bar
fig, ax = plt.subplots(figsize=(5.5, 3)); o = np.argsort(pavg); ax.barh([ALGS[i] for i in o][::-1], pavg[o][::-1], color=["#d62728" if ALGS[i] == "IABO" else "#999" for i in o][::-1])
ax.set_xlabel("average rank over 31 instances (lower = better)"); fig.tight_layout(); fig.savefig("figures/pooled_rank.pdf"); fig.savefig("figures/pooled_rank.png", dpi=200); plt.close(fig)
# rotated convergence figure
fig, axs = plt.subplots(1, 3, figsize=(11, 3))
for a_, f in zip(axs, ["R1 Ellipsoid", "R3 Rastrigin", "R4 Ackley"]):
    for a in ALGS:
        C = np.vstack(rot[(rot.func == f) & (rot.alg == a)].curve.values); a_.semilogy(np.maximum(np.median(C, 0), 1e-20), label=a, color=colors[a], lw=1.6 if a == "IABO" else 1)
    a_.set_title(f); a_.set_xlabel("iteration"); a_.grid(alpha=.3)
axs[0].set_ylabel("median error"); axs[0].legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig("figures/convergence_rot.pdf"); fig.savefig("figures/convergence_rot.png", dpi=200); plt.close(fig)
# engineering convergence
fig, axs = plt.subplots(1, 3, figsize=(11, 3))
for a_, f in zip(axs, ENG):
    for a in ALGS:
        C = np.vstack(eng[(eng.func == f) & (eng.alg == a)].curve.values); a_.semilogy(np.median(C, 0), label=a, color=colors[a], lw=1.6 if a == "IABO" else 1)
    a_.set_title(f); a_.set_xlabel("iteration"); a_.grid(alpha=.3)
axs[0].set_ylabel("median best objective"); axs[0].legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig("figures/convergence_eng.pdf"); fig.savefig("figures/convergence_eng.png", dpi=200); plt.close(fig)
pickle.dump(dict(rot_wtl=ROT_WTL, eng_wtl=ENG_WTL, wtl_dim=wtl_by_dim), open("results/wtl_extra.pkl", "wb")); out.close()
