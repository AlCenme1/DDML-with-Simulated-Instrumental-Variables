#!/bin/bash
# Evaluacion calibrada (plasmode) con la deriva medida en la placa de calibracion.
# Desde la raiz del repo:  JOBS=8 REPS=500 bash code/run_plasmode.sh
cd "$(dirname "$0")/.."
J=${JOBS:-8}; R=${REPS:-500}; OUT=results/plasmode; mkdir -p $OUT
DRIFT=data/plate/drift_empirical_plate_16-23oct.csv
[ -f $DRIFT ] || python3 code/plasmode_ddml_siv.py calibrate \
   --plate data/plate/placa_YE_16-23oct_formato_largo.csv --out $DRIFT
run(){ python3 code/plasmode_ddml_siv.py run --drift $1 --drift-file $DRIFT --n-units $2 --rho $3 \
  --strength $4 --reps $R --jobs $J --out $OUT/pm_$1_n$2_rho$3_$4.csv > $OUT/log_$1_n$2_rho$3_$4.txt 2>&1; }
for d in empirical ar1; do for n in 15 30 60 120; do run $d $n 0.9 strong; done; done
run empirical 15 0.0 strong
for n in 15 60; do run empirical $n 0.9 weak; done
