"""Resume results/blocks/*.csv (code/block_designs.py)."""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_table1 import summ

def main(folder):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(folder + "/*_N*.csv"))], ignore_index=True)
    df = df.drop_duplicates(["design", "first_stage", "N", "rep", "estimator"])
    rows = []
    for key, g in df.groupby(["first_stage", "design", "N", "estimator"]):
        r = dict(zip(["first_stage", "design", "N", "estimator"], key))
        r.update(summ(g))
        if "F_R" in g and g["F_R"].notna().any():
            r["F_R"] = np.median(g["F_R"].dropna())
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(folder, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/blocks")
