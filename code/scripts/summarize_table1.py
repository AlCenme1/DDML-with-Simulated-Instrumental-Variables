"""Resume results/table1/*.csv (code/table1_redesign.py)."""
import glob
import os
import sys

import numpy as np
import pandas as pd

BETA1 = 1.0
ORDER = ["OLS", "FE-OLS", "2SLS", "DDML-SIV (simulated)", "DDML-F (simulated)"]


def summ(g):
    e = (g["beta1"] - BETA1).dropna()
    out = dict(reps=len(e), bias=np.median(e), mad=np.median(np.abs(e)),
               rmse=float(np.sqrt(np.mean(e ** 2))),
               cov_wald=g["cov_wald"].mean(),
               len_wald=np.median(g["len_wald"]))
    if "F_X" in g and g["F_X"].notna().any():
        out["F_X"] = np.median(g["F_X"].dropna())
        for k in ("proj", "sub"):
            out["cov_ar_" + k] = g["cov_ar_" + k].mean()
            out["unb_ar_" + k] = g["unb_ar_" + k].mean()
            out["len_ar_" + k] = np.nanmedian(g["len_ar_" + k])
            out["rej0_ar_" + k] = g["rej0_ar_" + k].mean()
    return out


def main(folder):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(folder + "/*_N*.csv"))],
                   ignore_index=True)
    df["design"] = np.where(df["strength"] == "strong", "strong", "C=" +
                            df["C"].round(4).astype(str))
    df = df.drop_duplicates(["first_stage", "design", "N", "rep", "estimator"])
    rows = []
    for key, g in df.groupby(["first_stage", "design", "N", "estimator"]):
        r = dict(zip(["first_stage", "design", "N", "estimator"], key))
        r.update(summ(g))
        rows.append(r)
    res = pd.DataFrame(rows)
    res["estimator"] = pd.Categorical(res["estimator"], ORDER, ordered=True)
    res = res.sort_values(["first_stage", "design", "N", "estimator"])
    res.to_csv(os.path.join(folder, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/table1")
