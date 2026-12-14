"""Resume los CSV de code/scenarios_extra.py: sesgo mediano, MAD, cobertura
Wald, cobertura y proporcion no acotada de Anderson-Rubin, F mediano."""
import glob
import sys

import numpy as np
import pandas as pd

BETA1 = 1.0
ORDER = ["OLS", "FE-OLS", "2SLS", "DDML-SIV (learned)",
         "DDML-SIV (simulated)", "DDML-SIV (simulated, misspecified)"]


def summ(g):
    err = (g["beta1"] - BETA1).dropna()
    out = dict(reps=len(err), bias=np.median(err), mad=np.median(np.abs(err)),
               cov_wald=g["cov_wald"].mean())
    if "cov_ar" in g and g["cov_ar"].notna().any():
        out["cov_ar"] = g["cov_ar"].mean()
        out["ar_unb"] = np.isinf(g["len_ar"]).mean()
        fin = g["len_ar"][np.isfinite(g["len_ar"])]
        out["ar_len_med"] = np.nanmedian(g["len_ar"]) if len(fin) else np.inf
    if "firstF" in g and g["firstF"].notna().any():
        out["F_med"] = np.median(g["firstF"].dropna())
    return pd.Series(out)


def main(folder):
    frames = [pd.read_csv(f) for f in sorted(glob.glob(folder + "/*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["rep"].astype(str) != "rep"]
    df = df.drop_duplicates(subset=["scenario", "K_instr", "N", "rep",
                                    "estimator"])
    for c in ["beta1", "se", "cov_wald", "len_wald", "cov_ar", "len_ar",
              "firstF"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    rows = []
    for key, g in df.groupby(["scenario", "K_instr", "N", "estimator"]):
        r = dict(zip(["scenario", "K_instr", "N", "estimator"], key))
        r.update(summ(g).to_dict())
        rows.append(r)
    res = pd.DataFrame(rows)
    res["estimator"] = pd.Categorical(res["estimator"], ORDER, ordered=True)
    res = res.sort_values(["scenario", "K_instr", "N", "estimator"])
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))
    res.to_csv(folder + "/summary.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/scenarios")
