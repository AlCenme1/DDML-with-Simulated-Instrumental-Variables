#!/bin/bash
# Tabla 2 con el instrumento simulado y la primera etapa de la Seccion 3.2.
#   JOBS=2 bash code/run_plasmode_net.sh
cd "$(dirname "$0")/.."
JOBS=${JOBS:-2}; OUT=results/plasmode_net; mkdir -p $OUT
for d in empirical ar1; do
  for n in 15 30 60; do
    R=100; [ $n = 15 ] && R=200
    python3 code/plasmode_net.py --drift $d --n-units $n --reps $R --jobs $JOBS --out $OUT/${d}_n${n}.csv
    echo "done $d $n $(date +%T)"
  done
done
python3 code/plasmode_net.py --drift empirical --n-units 15 --rho 0.0 --reps 200 --jobs $JOBS --out $OUT/extra_empirical_n15_rho0.csv
for n in 15 60; do
  R=100; [ $n = 15 ] && R=200
  python3 code/plasmode_net.py --drift empirical --n-units $n --strength weak --reps $R --jobs $JOBS --out $OUT/extra_empirical_n${n}_weak.csv
done
