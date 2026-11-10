#!/bin/bash
# Grilla principal de Monte Carlo (Tablas 4-8). Ejecutar desde la raiz del repo:
#   nohup bash code/run_montecarlo.sh > mc.log 2>&1 &
# Cada escenario escribe su CSV con checkpoint (se puede relanzar y retoma).
cd "$(dirname "$0")/.."
REPS=${REPS:-500}; JOBS=${JOBS:-8}; HSD=0.5
OUT=results/monte_carlo; mkdir -p $OUT
for FS in linear nonlinear; do for ST in strong weak; do for N in 20 40 80; do for RHO in 0.0 0.9; do
  TAG="${FS}_${ST}_N${N}_rho${RHO//./_}"
  python3 code/Major_v2.py --n-units $N --t-periods 50 --rho $RHO --first-stage $FS \
    --strength $ST --h-sd $HSD --eta-tv 0.1 --reps $REPS --jobs $JOBS \
    --out $OUT/${TAG}.csv > $OUT/${TAG}.log 2>&1
done; done; done; done
for PEN in none uniform adaptive; do for RHO in 0.0 0.9; do
  TAG="penalty_${PEN}_nonlinear_weak_N40_rho${RHO//./_}"
  python3 code/Major_v2.py --n-units 40 --t-periods 50 --rho $RHO --first-stage nonlinear \
    --strength weak --h-sd $HSD --eta-tv 0.1 --penalty $PEN --reps $REPS --jobs $JOBS \
    --out $OUT/${TAG}.csv > $OUT/${TAG}.log 2>&1
done; done
python3 code/scripts/summarize_all.py $OUT
