"""Convierte la exportacion del SPECTROstar Nano (bloques por ciclo) a formato largo."""
import sys, re, openpyxl, pandas as pd
f, out = sys.argv[1], sys.argv[2]
rows = list(openpyxl.load_workbook(f, data_only=True, read_only=True).worksheets[0].iter_rows(values_only=True))
recs = []; cyc = None; sec = None; blank_used = {}
for k, r in enumerate(rows):
    c0 = r[0]
    if isinstance(c0, str) and c0.startswith("Cycle"):
        m = re.match(r"Cycle (\d+) \((\d+) h(?: (\d+) min)?\)", c0)
        cyc = (int(m.group(1)), int(m.group(2)) + (int(m.group(3)) if m.group(3) else 0) / 60.0)
    if r[1] in ("1. Raw Data (600)", "2. Blank corrected based on Raw Data (600)"):
        sec = "raw" if r[1].startswith("1") else "blankcorr"
    if isinstance(c0, str) and len(c0) == 1 and c0 in "ABCDEFGH" and cyc:
        for col in range(1, 13):
            v = r[col]
            if v is not None:
                recs.append(dict(cycle=cyc[0], time_h=cyc[1], well=f"{c0}{col}", row=c0, col=col, section=sec, od=float(v)))
    if isinstance(r[14], str) and r[14].startswith("Blank"):
        blank_used[cyc[0]] = float(r[14].split()[-1].replace(",", "."))
d = pd.DataFrame(recs)
raw = d[d.section == "raw"].drop(columns="section").rename(columns={"od": "od_raw"})
bc = d[d.section == "blankcorr"][["cycle", "well", "od"]].rename(columns={"od": "od_machine_blankcorr"})
L = raw.merge(bc, on=["cycle", "well"], how="left")
L["machine_role"] = L.groupby("well").od_machine_blankcorr.transform(lambda x: "sample" if x.notna().any() else "blank")
L["machine_blank_value"] = L.cycle.map(blank_used)
L.to_csv(out, index=False)
print("ciclos:", L.cycle.nunique(), "tiempo:", L.time_h.min(), "-", L.time_h.max(), "h")
print("pocillos leidos:", L.well.nunique())
for role in ["sample", "blank"]:
    print(role, sorted(L[L.machine_role == role].well.unique(), key=lambda w: (w[0], int(w[1:]))))
print("valor de blanco usado por el equipo:", sorted(set(round(v, 4) for v in blank_used.values()))[:5])
