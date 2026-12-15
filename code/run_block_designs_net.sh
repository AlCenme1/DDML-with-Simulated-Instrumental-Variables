#!/bin/bash
# Disenos de un solo bloque con la primera etapa de la Seccion 3.2 (red).
#   JOBS=2 bash code/run_block_designs_net.sh
cd "$(dirname "$0")/.."
REPS=${REPS:-500}; JOBS=${JOBS:-2}; OUT=results/blocks_net; mkdir -p $OUT
for N in 40 20 80; do for FS in linear nonlinear; do for D in regime-only growth-only; do
  python3 code/block_designs.py --learned --design $D --first-stage $FS --n-units $N --reps $REPS --jobs $JOBS --out $OUT/${D}_${FS}_N${N}.csv
done; echo "done $FS N$N $(date +%T)"; done; done
