#!/bin/bash
# Disenos de bloques (rho = 0.9, instrumentos fuertes). Desde la raiz del repo:
#   JOBS=8 REPS=500 bash code/run_block_designs.sh
cd "$(dirname "$0")/.."
REPS=${REPS:-500}; JOBS=${JOBS:-2}; OUT=results/blocks; mkdir -p $OUT
for N in 40 20 80; do for FS in linear nonlinear; do for D in regime-only growth-only two-block; do
  python3 code/block_designs.py --design $D --first-stage $FS --n-units $N --reps $REPS --jobs $JOBS --out $OUT/${D}_${FS}_N${N}.csv
done; echo "done $FS N$N"; done; done
