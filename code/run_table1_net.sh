#!/bin/bash
# Tabla 1 con la primera etapa de la Seccion 3.2 (red sobre el instrumento
# simulado). Ejecutar desde la raiz del repo:
#   JOBS=2 bash code/run_table1_net.sh
# Lineal: 500 replicas (Tabla 1); no lineal: REPS_NL replicas (Web Table 14).
cd "$(dirname "$0")/.."
JOBS=${JOBS:-2}; REPS=${REPS:-500}; REPS_NL=${REPS_NL:-200}
OUT=results/table1_net; mkdir -p $OUT
for FS in linear nonlinear; do
  if [ $FS = linear ]; then C4=0.55; C10=0.73; R=$REPS; else C4=0.92; C10=1.23; R=$REPS_NL; fi
  for N in 40 20 80; do
    python3 code/table1_net.py --first-stage $FS --strength strong --n-units $N --reps $R --jobs $JOBS --out $OUT/${FS}_strong_N${N}.csv
    python3 code/table1_net.py --first-stage $FS --strength weak --C $C10 --n-units $N --reps $R --jobs $JOBS --out $OUT/${FS}_F10_N${N}.csv
    python3 code/table1_net.py --first-stage $FS --strength weak --C $C4 --n-units $N --reps $R --jobs $JOBS --out $OUT/${FS}_F4_N${N}.csv
    python3 code/table1_net.py --first-stage $FS --strength weak --C 0.1414 --n-units $N --reps $R --jobs $JOBS --out $OUT/${FS}_F05_N${N}.csv
    echo "done $FS N$N $(date +%T)"
  done
done
