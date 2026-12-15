"""LaTeX de la Tabla 1 redisenada (y su version no lineal / AR para el
suplemento) a partir de results/table1/summary.csv."""
import sys
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd

S = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "results/table1/summary.csv")
NS = (20, 40, 80)
EST = [("OLS", "OLS"), ("FE-OLS", "FE-OLS"), ("2SLS", "2SLS"),
       ("DDML-SIV (simulated)", "DDML-SIV"), ("DDML-F (simulated)", "DDML-F")]
DESIGNS = {"linear": [("strong", "Panel A. Strong instruments"),
                      ("C=0.73", "Panel B. Weak instruments, $F_X\\approx10$"),
                      ("C=0.55", "Panel C. Weak instruments, $F_X\\approx4$"),
                      ("C=0.1414", "Panel D. Nearly unidentified, $F_X<1$")],
           "nonlinear": [("strong", "Panel A. Strong instruments"),
                         ("C=1.23", "Panel B. Weak instruments, $F_X\\approx10$"),
                         ("C=0.92", "Panel C. Weak instruments, $F_X\\approx4$"),
                         ("C=0.1414", "Panel D. Nearly unidentified, $F_X<1$")]}


def r(x, d=2):
    if pd.isna(x):
        return "--"
    if np.isinf(x):
        return "$\\infty$"
    s = str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))
    if s.startswith("-"):
        s = "0.00" if float(s) == 0 else "$-$" + s[1:]
    return s


def ln(x):
    if pd.isna(x) or np.isinf(x):
        return r(x)
    return r(x, 1) if x >= 10 else r(x, 2)


def get(fs, des, N, est):
    q = S[(S.first_stage == fs) & (S.design == des) & (S.N == N) & (S.estimator == est)]
    return q.iloc[0] if len(q) else None


def panel(fs, des, title):
    strong = des == "strong"
    err = "rmse" if strong else "mad"
    out = ["\\hline",
           "Estimator & " + " & ".join(["Bias & %s & Cov. & Length" % ("RMSE" if strong else "MAD")] * 3) + " \\\\",
           "\\hline", "\\multicolumn{13}{l}{\\textbf{%s}} \\\\" % title]
    for est, lab in EST:
        cells = []
        for N in NS:
            g = get(fs, des, N, est)
            cells += [r(g.bias), r(g[err]), r(g.cov_wald), ln(g.len_wald)]
        out.append(lab + " & " + " & ".join(cells) + " \\\\")
    cells = []
    for N in NS:
        g = get(fs, des, N, "DDML-SIV (simulated)")
        cells += ["", "", r(g.cov_ar_sub), ln(g.len_ar_sub)]
    out.append("\\quad AR & " + " & ".join(cells) + " \\\\")
    if not strong:
        out.append("\\quad AR unbounded & " + " & ".join(
            "\\multicolumn{4}{c}{%s}" % r(get(fs, des, N, "DDML-SIV (simulated)").unb_ar_sub)
            for N in NS) + " \\\\")
        out.append("\\quad $F_X$ & " + " & ".join(
            "\\multicolumn{4}{c}{%s}" % r(get(fs, des, N, "DDML-SIV (simulated)").F_X, 1)
            for N in NS) + " \\\\")
    return out


def table(fs):
    rows = ["\\Hline",
            " & \\multicolumn{4}{c}{$N=20$} & \\multicolumn{4}{c}{$N=40$} & \\multicolumn{4}{c}{$N=80$} \\\\"]
    for des, title in DESIGNS[fs]:
        rows += panel(fs, des, title)
    rows.append("\\hline")
    return "\n".join(rows)


def ar_table():
    rows = []
    for fs in ("linear", "nonlinear"):
        for des, title in DESIGNS[fs]:
            for N in NS:
                g = get(fs, des, N, "DDML-SIV (simulated)")
                rows.append(" & ".join([
                    "%s, %s" % ("Linear" if fs == "linear" else "Nonlinear",
                                title.split(". ")[1].replace("Weak instruments, ", "").replace("instruments", "").strip()),
                    str(N), r(g.F_X, 1),
                    r(g.cov_ar_proj), r(g.unb_ar_proj), ln(g.len_ar_proj), r(g.rej0_ar_proj),
                    r(g.cov_ar_sub), r(g.unb_ar_sub), ln(g.len_ar_sub), r(g.rej0_ar_sub)]) + " \\\\")
    return "\n".join(rows)


if __name__ == "__main__":
    open("results/table1/tab_linear.tex", "w").write(table("linear"))
    open("results/table1/tab_nonlinear.tex", "w").write(table("nonlinear"))
    open("results/table1/tab_ar.tex", "w").write(ar_table())
    print(table("linear"))


def block_panel(fs="linear", path="results/blocks/summary.csv"):
    B = pd.read_csv(path)

    def g(des, N, est):
        q = B[(B.first_stage == fs) & (B.design == des) & (B.N == N) & (B.estimator == est)]
        return q.iloc[0]
    out = ["\\hline",
           "Estimator & " + " & ".join(["Bias & MAD & Cov. & Length"] * 3) + " \\\\",
           "\\hline",
           "\\multicolumn{13}{l}{\\textbf{Panel E. One block only (strong perturbations)}} \\\\"]
    for des, lab, Fk, Flab in (("regime-only", "Regime-shifting block only", "F_X", "$F_X$"),
                               ("growth-only", "Growth-shifting block only", "F_R", "$F_R$")):
        out.append("\\multicolumn{13}{l}{\\textit{%s}} \\\\" % lab)
        for est, el in (("2SLS", "2SLS"), ("DDML-SIV (simulated)", "DDML-SIV")):
            cells = []
            for N in NS:
                x = g(des, N, est)
                cells += [r(x.bias), r(x.mad), r(x.cov_wald), ln(x.len_wald)]
            out.append(el + " & " + " & ".join(cells) + " \\\\")
        cells = []
        for N in NS:
            x = g(des, N, "DDML-SIV (simulated)")
            cells += ["", "", r(x.cov_ar_sub), ln(x.len_ar_sub)]
        out.append("\\quad AR & " + " & ".join(cells) + " \\\\")
        out.append("\\quad AR unbounded & " + " & ".join(
            "\\multicolumn{4}{c}{%s}" % r(g(des, N, "DDML-SIV (simulated)").unb_ar_sub) for N in NS) + " \\\\")
        out.append("\\quad %s & " % Flab + " & ".join(
            "\\multicolumn{4}{c}{%s}" % r(g(des, N, "DDML-SIV (simulated)")[Fk], 1) for N in NS) + " \\\\")
    return out


def block_table_all():
    """Tabla del suplemento: todos los disenos de bloques, lineal y no lineal."""
    B = pd.read_csv("results/blocks/summary.csv")
    rows = []
    for fs in ("linear", "nonlinear"):
        for des in ("two-block", "regime-only", "growth-only"):
            for N in NS:
                q = B[(B.first_stage == fs) & (B.design == des) & (B.N == N)]
                t = q[q.estimator == "2SLS"].iloc[0]
                d = q[q.estimator == "DDML-SIV (simulated)"].iloc[0]
                rows.append(" & ".join([
                    "%s, %s" % ("Linear" if fs == "linear" else "Nonlinear", des), str(N),
                    r(d.F_X, 1), r(d.F_R, 1), r(t.bias), r(t.cov_wald),
                    r(d.bias), r(d.mad), r(d.cov_ar_sub), r(d.unb_ar_sub), ln(d.len_ar_sub)]) + " \\\\")
    return "\n".join(rows)


if __name__ == "__main__":
    main_tab = table("linear").rsplit("\\hline", 1)[0] + "\n".join(block_panel()) + "\n\\hline"
    open("results/table1/tab_main.tex", "w").write(main_tab)
    open("results/blocks/tab_blocks.tex", "w").write(block_table_all())
