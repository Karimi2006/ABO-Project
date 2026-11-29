import pandas as pd, re
def esc(s): return s.replace("±", r"$\pm$").replace("e-", r"e$-$").replace("e+", "e+")
for tag in ("standard", "shifted"):
    T = pd.read_csv(f"results/table_mean_std_{tag}.csv", dtype=str).fillna("0")
    cols = list(T.columns); lines = [r"\begin{tabular}{l" + "c"*(len(cols)-1) + "}", r"\toprule", " & ".join(cols) + r" \\", r"\midrule"]
    for _, r in T.iterrows():
        lines.append(" & ".join(esc(str(x)) for x in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"paper/table_{tag}.tex", "w").write("\n".join(lines))
A = pd.read_csv("results/ablation_mean.csv", index_col=0)
f = lambda x: "0" if x == 0 else f"{x:.2e}"
lines = [r"\begin{tabular}{l" + "c"*A.shape[1] + "}", r"\toprule", "F & " + " & ".join(A.columns) + r" \\", r"\midrule"]
for i, r in A.iterrows(): lines.append(i + " & " + " & ".join(f(x) for x in r.values) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
open("paper/table_ablation.tex", "w").write("\n".join(lines))
