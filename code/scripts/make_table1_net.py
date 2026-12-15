"""Tablas LaTeX desde results/table1_net, results/blocks_net y
results/plasmode_net (ejecutar summarize_table1_net.py antes).

Escribe:
  results/table1_net/tab_main.tex      Tabla 1 (primer paso lineal, A-E)
  results/table1_net/tab_nonlinear.tex Web Table (primer paso no lineal)
  results/table1_net/tab_firststage.tex Web Table (Teorema 1: S y red)
  results/table1_net/tab_ar.tex        Web Table (AR proyeccion/subvector)
  results/plasmode_net/tab_plasmode.tex Tabla 2
"""
import os

import numpy as np
import pandas as pd

NS = (20, 40, 80)
DES = {"linear": [("strong", np.nan), ("weak", 0.73), ("weak", 0.55),
                  ("weak", 0.1414)],
       "nonlinear": [("strong", np.nan), ("weak", 1.23), ("weak", 0.92),
                     ("weak", 0.1414)]}
TITLES = ["Panel A. Strong instruments",
          "Panel B. Weak instruments, $F_X\\approx10$",
          "Panel C. Weak instruments, $F_X\\approx4$",
          "Panel D. Nearly unidentified, $F_X<1$"]
ROWS = [("OLS", "OLS"), ("FE-OLS", "FE-OLS"), ("2SLS", "2SLS"),
        ("Fuller, raw", "Fuller"), ("2SLS, simulated", "2SLS, simulated"),
        ("DDML-SIV, learned S=200", "DDML-SIV"),
        ("DDML-SIV, learned S=1", "DDML-SIV, $S=1$"),
        ("DDML-F, learned S=200", "DDML-F")]
ROWS_SUPP = ROWS[:-1] + [("DDML-SIV, raw S=200", "DDML-SIV, raw"),
                          ("DDML-F, learned S=200", "DDML-F")]

S = pd.read_csv("results/table1_net/summary.csv")


def r(x, k=2):
    if pd.isna(x):
        return ""
    if np.isinf(x):
        return "$\\infty$"
    if k == 2 and abs(x) >= 100:
        return "%.0f" % x
    if k == 2 and abs(x) >= 10:
        return "%.1f" % x
    s = ("%." + str(k) + "f") % x
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def get(fs, strength, C, N, est):
    q = S[(S.first_stage == fs) & (S.strength == strength) & (S.N == N)
          & (S.estimator == est)]
    if strength != "strong":
        q = q[np.isclose(q.C, C)]
    return q.iloc[0] if len(q) else None


def header(second):
    return ["\\hline",
            "Estimator & " + " & ".join(["Bias & %s & Cov. & Length" % second]
                                        * 3) + " \\\\", "\\hline"]


def panel(fs, i, rows, skip=()):
    strength, C = DES[fs][i]
    second = "RMSE" if i == 0 else "MAD"
    out = header(second) if i else ["\\hline"] + header(second)[1:]
    out.append("\\multicolumn{13}{l}{\\textbf{%s}} \\\\" % TITLES[i])
    for est, lab in rows:
        if est in skip:
            continue
        cells = []
        for N in NS:
            g = get(fs, strength, C, N, est)
            if g is None:
                cells += ["", "", "", ""]
                continue
            cells += [r(g.bias), r(g.rmse if i == 0 else g.mad),
                      r(g.cov_wald), r(g.len_wald)]
        out.append(lab + " & " + " & ".join(cells) + " \\\\")
    cells, unb, fx = [], [], []
    for N in NS:
        g = get(fs, strength, C, N, "DDML-SIV, learned S=200")
        cells += ["", "", r(g.cov_ar_sub), r(g.len_ar_sub)]
        unb.append("\\multicolumn{4}{c}{%s}" % r(g.unb_ar_sub))
        fx.append("\\multicolumn{4}{c}{%s}" % r(g.F_X, 1))
    out.append("\\quad AR & " + " & ".join(cells) + " \\\\")
    if i > 0:
        out.append("\\quad AR unbounded & " + " & ".join(unb) + " \\\\")
        out.append("\\quad $F_X$ & " + " & ".join(fx) + " \\\\")
    return out


def block_panel(fs="linear"):
    path = "results/blocks_net/summary.csv"
    if not os.path.exists(path):
        return []
    B = pd.read_csv(path)

    def g(des, N, est):
        q = B[(B.first_stage == fs) & (B.design == des) & (B.N == N)
              & (B.estimator == est)]
        return q.iloc[0]
    out = header("MAD")
    out.append("\\multicolumn{13}{l}{\\textbf{Panel E. One block only "
               "(strong perturbations)}} \\\\")
    for des, title, fname in (("regime-only", "Regime-shifting block only",
                               "F_X"),
                              ("growth-only", "Growth-shifting block only",
                               "F_R")):
        out.append("\\multicolumn{13}{l}{\\textit{%s}} \\\\" % title)
        for est, lab in (("2SLS", "2SLS"), ("DDML-SIV, learned", "DDML-SIV")):
            cells = []
            for N in NS:
                x = g(des, N, est)
                cells += [r(x.bias), r(x.mad), r(x.cov_wald), r(x.len_wald)]
            out.append(lab + " & " + " & ".join(cells) + " \\\\")
        cells, unb, ff = [], [], []
        for N in NS:
            x = g(des, N, "DDML-SIV, learned")
            cells += ["", "", r(x.cov_ar_sub), r(x.len_ar_sub)]
            unb.append("\\multicolumn{4}{c}{%s}" % r(x.unb_ar_sub))
            ff.append("\\multicolumn{4}{c}{%s}" % r(x[fname], 1))
        out.append("\\quad AR & " + " & ".join(cells) + " \\\\")
        out.append("\\quad AR unbounded & " + " & ".join(unb) + " \\\\")
        out.append("\\quad $%s_%s$ & " % ("F", fname[-1]) + " & ".join(ff)
                   + " \\\\")
    return out


def blocks_main_table(fs="linear"):
    """Tabla del texto principal con los disenos de un solo bloque."""
    out = ["\\Hline",
           " & \\multicolumn{4}{c}{$N=20$} & \\multicolumn{4}{c}{$N=40$} & "
           "\\multicolumn{4}{c}{$N=80$} \\\\"]
    bp = block_panel(fs)
    # quitar la fila de titulo del panel y la primera regla
    bp = [x for x in bp if "Panel E" not in x]
    out += bp[0:]
    out.append("\\hline")
    return "\n".join(out)


def main_table(fs="linear", with_e=True, rows=None, skip_weak=()):
    rows = rows or ROWS
    out = ["\\Hline",
           " & \\multicolumn{4}{c}{$N=20$} & \\multicolumn{4}{c}{$N=40$} & "
           "\\multicolumn{4}{c}{$N=80$} \\\\"]
    for i in range(4):
        out += panel(fs, i, rows, skip=() if i == 0 else skip_weak)
    if with_e:
        out += block_panel(fs)
    out.append("\\hline")
    return "\n".join(out)


def firststage_table():
    """Teorema 1: error L2 relativo del primer paso, F_X y MAD de
    DDML-SIV, instrumento simulado crudo o suavizado por la red, S=1 y 200."""
    lines = []
    for fs in ("linear", "nonlinear"):
        for i, (strength, C) in enumerate(DES[fs][:3]):
            lab = ("Linear" if fs == "linear" else "Nonlinear") + ", " + \
                ["strong", "$F_X\\approx10$", "$F_X\\approx4$"][i]
            for N in NS:
                cells = [lab, str(N)]
                for S_ in (1, 200):
                    for kind in ("raw", "learned"):
                        g = get(fs, strength, C, N,
                                "DDML-SIV, %s S=%d" % (kind, S_))
                        cells += [r(g.fs_rel_err), r(g.F_X, 1),
                                  r(g.rmse if i == 0 else g.mad)]
                lines.append(" & ".join(cells) + " \\\\")
            lines.append("\\addlinespace")
    return "\n".join(lines[:-1])


def ar_table():
    rows = []
    for fs in ("linear", "nonlinear"):
        for i, (strength, C) in enumerate(DES[fs]):
            lab = ("Linear" if fs == "linear" else "Nonlinear") + ", " + \
                ["strong", "$F_X\\approx10$", "$F_X\\approx4$", "$F_X<1$"][i]
            for N in NS:
                g = get(fs, strength, C, N, "DDML-SIV, learned S=200")
                rows.append(" & ".join([
                    lab, str(N), r(g.F_X, 1),
                    r(g.cov_ar_proj), r(g.unb_ar_proj), r(g.len_ar_proj),
                    r(g.rej0_ar_proj), r(g.cov_ar_sub), r(g.unb_ar_sub),
                    r(g.len_ar_sub), r(g.rej0_ar_sub)]) + " \\\\")
            rows.append("\\addlinespace")
    return "\n".join(rows[:-1])


def plasmode_table():
    path = "results/plasmode_net/summary.csv"
    if not os.path.exists(path):
        return ""
    P = pd.read_csv(path)
    out = []
    for drift, title in (("empirical", "Empirical drift"),
                         ("ar1", "AR(1) drift")):
        out.append("\\multicolumn{9}{l}{\\textit{%s}} \\\\" % title)
        for N in (15, 30, 60):
            def g(est):
                return P[(P.drift == drift) & (P.N == N) & (P.rho == 0.9)
                         & (P.strength == "strong")
                         & (P.estimator == est)].iloc[0]
            fe, ts, dd = g("FE-OLS"), g("2SLS"), g("DDML-SIV, learned")
            out.append(" & ".join([
                str(N), r(dd.F_X, 1), r(fe.bias), r(fe.cov_wald), r(ts.mad),
                r(ts.cov_wald), r(dd.mad), r(dd.cov_wald),
                "%s (%s)" % (r(dd.cov_ar_sub), r(dd.unb_ar_sub))]) + " \\\\")
    return "\n".join(out)


def blocks_table():
    B = pd.read_csv("results/blocks_net/summary.csv")
    rows = []
    for fs in ("linear", "nonlinear"):
        for des in ("regime-only", "growth-only"):
            for N in NS:
                q = B[(B.first_stage == fs) & (B.design == des) & (B.N == N)]
                t = q[q.estimator == "2SLS"].iloc[0]
                d = q[q.estimator == "DDML-SIV, learned"].iloc[0]
                rows.append(" & ".join([
                    "%s, %s" % ("Linear" if fs == "linear" else "Nonlinear",
                                des), str(N),
                    r(d.F_X, 1), r(d.F_R, 1), r(t.bias), r(t.cov_wald),
                    r(d.bias), r(d.mad), r(d.cov_ar_sub), r(d.unb_ar_sub),
                    r(d.len_ar_sub)]) + " \\\\")
            rows.append("\\addlinespace")
    return "\n".join(rows[:-1])


def plasmode_web_table():
    P = pd.read_csv("results/plasmode_net/summary.csv")
    out = []
    groups = [("empirical", 0.9, "strong", (15, 30, 60),
               "Empirical drift, $\\rho=0.9$, strong"),
              ("ar1", 0.9, "strong", (15, 30, 60),
               "AR(1) drift, $\\rho=0.9$, strong"),
              ("empirical", 0.0, "strong", (15,),
               "Empirical drift, $\\rho=0$, strong"),
              ("empirical", 0.9, "weak", (15, 60),
               "Empirical drift, $\\rho=0.9$, weak ($s_N=(NT)^{-1/2}$)")]
    for drift, rho, st, Ns, title in groups:
        out.append("\\multicolumn{11}{l}{\\textit{%s}} \\\\" % title)
        for N in Ns:
            def g(est):
                return P[(P.drift == drift) & (P.N == N)
                         & np.isclose(P.rho, rho) & (P.strength == st)
                         & (P.estimator == est)].iloc[0]
            o, fe, ts, dd = g("OLS"), g("FE-OLS"), g("2SLS"), g(
                "DDML-SIV, learned")
            out.append(" & ".join([
                str(N), r(dd.F_X, 1), r(o.bias), r(o.cov_wald), r(fe.bias),
                r(fe.cov_wald), r(ts.mad), r(ts.cov_wald), r(dd.mad),
                r(dd.cov_wald),
                "%s (%s)" % (r(dd.cov_ar_sub), r(dd.unb_ar_sub))]) + " \\\\")
        out.append("\\midrule")
    return "\n".join(out[:-1])


if __name__ == "__main__":
    jobs = [("results/table1_net/tab_main.tex",
             lambda: main_table("linear", with_e=False,
                                skip_weak=("FE-OLS",))),
            ("results/blocks_net/tab_blocks_main.tex", blocks_main_table),
            ("results/table1_net/tab_nonlinear.tex",
             lambda: main_table("nonlinear", with_e=False, rows=ROWS_SUPP,
                                skip_weak=("FE-OLS",))),
            ("results/table1_net/tab_firststage.tex", firststage_table),
            ("results/table1_net/tab_ar.tex", ar_table),
            ("results/plasmode_net/tab_plasmode.tex", plasmode_table),
            ("results/blocks_net/tab_blocks.tex", blocks_table),
            ("results/plasmode_net/tab_plasmode_web.tex", plasmode_web_table)]
    for path, fn in jobs:
        try:
            t = fn()
        except (AttributeError, IndexError, KeyError, FileNotFoundError) as e:
            print("skip", path, type(e).__name__)
            continue
        if t:
            open(path, "w").write(t)
    print(open("results/table1_net/tab_main.tex").read())
