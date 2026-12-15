#!/bin/bash
# Tabla 1 redisenada (rho = 0.9). Ejecutar desde la raiz del repo:
#   JOBS=8 REPS=500 bash code/run_table1_redesign.sh
# C calibrado para F_X mediano ~4 y ~10 con N = 40 (instrumento simulado).
cd "$(dirname "$0")/.."
REPS=${REPS:-500}; JOBS=${JOBS:-2}; OUT=results/table1; mkdir -p $OUT
for N in 40 20 80; do
  for FS in linear nonlinear; do
    if [ $FS = linear ]; then C4=0.55; C10=0.73; else C4=0.92; C10=1.23; fi
    python3 code/table1_redesign.py --first-stage $FS --strength strong --n-units $N --reps $REPS --jobs $JOBS --out $OUT/${FS}_strong_N${N}.csv
    python3 code/table1_redesign.py --first-stage $FS --strength weak --C $C10 --n-units $N --reps $REPS --jobs $JOBS --out $OUT/${FS}_F10_N${N}.csv
    python3 code/table1_redesign.py --first-stage $FS --strength weak --C $C4 --n-units $N --reps $REPS --jobs $JOBS --out $OUT/${FS}_F4_N${N}.csv
    python3 code/table1_redesign.py --first-stage $FS --strength weak --C 0.1414 --n-units $N --reps $REPS --jobs $JOBS --out $OUT/${FS}_F05_N${N}.csv
    echo "done $FS N$N"
  done
done
