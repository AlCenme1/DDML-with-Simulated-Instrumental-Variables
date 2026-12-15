"""Resume results/table1_net/*.csv y results/plasmode_net/*.csv.

Salida: results/table1_net/summary.csv y results/plasmode_net/summary.csv.
Medianas para sesgo y error absoluto (los estimadores exactamente
identificados no tienen momentos finitos); RMSE solo se reporta tal cual.
"""
import glob
import os

import numpy as np
import pandas as pd

BETA1 = 1.0


def summ(g):
    err = g["beta1"] - BETA1
    out = dict(reps=g["rep"].nunique(), bias=err.median(),
               mad=err.abs().median(), rmse=float(np.sqrt((err ** 2).mean())),
               cov_wald=g["cov_wald"].mean(), len_wald=g["len_wald"].median())
    for c in ("F_X", "F_R", "fs_rel_err"):
        if c in g and g[c].notna().any():
            out[c] = g[c].median()
    if "used_net" in g and g["used_net"].notna().any():
        out["used_net"] = g["used_net"].mean()
    for k in ("proj", "sub"):
        c = "cov_ar_" + k
        if c in g and g[c].notna().any():
            out["cov_ar_" + k] = g[c].mean()
            out["unb_ar_" + k] = g["unb_ar_" + k].mean()
            out["len_ar_" + k] = np.nanmedian(g["len_ar_" + k].astype(float))
            out["rej0_ar_" + k] = g["rej0_ar_" + k].mean()
    return pd.Series(out)


def run(pattern, keys, out):
    fs = sorted(glob.glob(pattern))
    if not fs:
        return None
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    for k in keys:
        if k not in df:
            df[k] = np.nan
    if "strength" in keys:
        df["strength"] = df["strength"].fillna("strong")
    df = df.drop_duplicates(subset=keys + ["rep", "estimator"])
    for c in df.columns:
        if c.startswith(("len_", "cov_", "unb_", "rej0_", "F_", "fs_")):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    recs = []
    for k, g in df.groupby(keys + ["estimator"], sort=False, dropna=False):
        recs.append({**dict(zip(keys + ["estimator"], k)), **summ(g).to_dict()})
    S = pd.DataFrame(recs)
    S.to_csv(out, index=False)
    return S


if __name__ == "__main__":
    os.makedirs("results/table1_net", exist_ok=True)
    S = run("results/table1_net/*_N*.csv",
            ["first_stage", "strength", "C", "N"],
            "results/table1_net/summary.csv")
    if S is not None:
        print(S.round(3).to_string())
    B = run("results/blocks_net/*_N*.csv", ["design", "first_stage", "N"],
            "results/blocks_net/summary.csv")
    P = run("results/plasmode_net/*_n*.csv", ["drift", "N", "rho", "strength"],
            "results/plasmode_net/summary.csv")
    if P is not None:
        print(P.round(3).to_string())
