#!/bin/bash
# Piloto de DDML-F5 / DDML-F+ (k-class Fuller sobreidentificado). Desde la raiz del repo:
#   JOBS=2 REPS=100 bash code/run_extra.sh
cd "$(dirname "$0")/.."; OUT=results/extra_estimators; mkdir -p $OUT
for ST in weak strong; do for FS in nonlinear linear; do for RHO in 0.9 0.0; do
 python3 code/Major_v2.py --n-units 40 --t-periods 50 --rho $RHO --first-stage $FS --strength $ST \
   --h-sd 0.5 --eta-tv 0.1 --extra --reps ${REPS:-100} --jobs ${JOBS:-2} \
   --out $OUT/${FS}_${ST}_N40_rho${RHO//./_}.csv
done; done; done
