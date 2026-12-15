# Double/Debiased Machine Learning with Simulated Instrumental Variables for Endogenous Metabolic Regimes

Code, data, model and manuscript sources for the paper.

**Idea.** Comparing the growth a genome-scale metabolic model (GSMM) predicts with observed growth is a
causal-inference problem: the predicted rate is a generated regressor and a drifting assay confounder makes
OLS / within-culture regressions biased. The paper derives a two-block instrument design from complementary
slackness, proposes DDML-SIV (orthogonal PLIV score, culture-level cross-fitting) with Anderson–Rubin sets, and
uses a microplate calibration of *S. ruber* to size the experiment (~60 cultures). It designs that experiment and,
on the calibration plate itself, reports an empirical estimate of the transmission coefficient β₁ within the
limiting regime (Section `sec:empirical`, notebook `notebooks/empirical_beta1.ipynb`).

## Layout
```
code/            estimators and simulations
  Major_v2.py              Monte Carlo (Tables 4-8)
  ddml_siv_simulation.py   earlier version of the simulator (kept for provenance)
  plasmode_ddml_siv.py     calibrated (plasmode) evaluation: `calibrate` and `run`
  run_montecarlo.sh        full Monte Carlo grid + penalty study
  run_plasmode.sh          calibrated grid (empirical drift vs AR(1))
  scripts/                 tables, figures, dFBA, model curation
data/                      (now committed)
  plate/                   calibration plate (YE 2 and 7 g/L + blanks, 16-23 Oct) and the older 8-14 Oct plate,
                           drift_empirical_plate_16-23oct.csv (used for Table 8 / plasmode)
  raw/                     carbon-source pilot and raw reader exports
  Supplementary_Table_S2_phenotypes.csv
model/Sruber_CarveMe_SMIM_curated_v2.xml   curated GSMM (2,461 reactions, 1,622 metabolites, 780 genes)
results/
  monte_carlo/             simulation CSVs (linear/nonlinear x strong/weak x N=20/40/80 x rho=0/0.9) + penalty study
  plasmode/                calibrated-evaluation CSVs and logs
  dfba/                    dFBA calibration, phenotypes, shadow prices, validation
  memote/                  MEMOTE reports
figures/                   all figures (PDF/PNG)
manuscript/                .tex sources, bib files, highlights
supplement/                supplementary tables
```

## Reproduce
Python 3.6.8 was used on the cluster (numpy 1.19.5, scipy 1.5.4, pandas 1.1.5); `pip install -r requirements.txt`.
Run everything from the repository root.

1. **Monte Carlo** (Tables 4-8): `REPS=500 JOBS=8 bash code/run_montecarlo.sh` (resumes from checkpoints).
   The tables/figures: `python code/scripts/summarize_all.py results/monte_carlo`, then
   `make_main_tables.py`, `make_weak_inference_table.py`, `make_figures.py`, `make_oup_tables.py`.
2. **Calibration plate → drift**:
   `python code/plasmode_ddml_siv.py calibrate --plate data/plate/placa_YE_16-23oct_formato_largo.csv --out data/plate/drift_empirical_plate_16-23oct.csv`
   (blanks excluded; deviations from the condition median at each time, minus the well mean, 9-h moving average).
   Figure: `python code/scripts/make_plate_calibration_fig_v2.py`.
3. **Calibrated evaluation (Table 8)**: `JOBS=8 REPS=500 bash code/run_plasmode.sh`; table: `python code/scripts/make_plasmode_table.py`.
   Committed results in `results/plasmode/` use 100-200 replications (local run).
4. **Model curation and checks**: `python code/scripts/curate_isru_v2.py IN.xml OUT.xml` (reverse-only reactions
   rewritten forward; 3 proton-imbalanced siderophore-Fe reactions balanced); MEMOTE:
   `memote report snapshot model/Sruber_CarveMe_SMIM_curated_v2.xml` (GLPK may hang on the stoichiometric-consistency
   MILP; skip `test_find_unconserved_metabolites` / `test_find_inconsistent_min_stoichiometry` if needed).
5. **dFBA and Fig. 1**: `python code/scripts/dfba_isru.py model/Sruber_CarveMe_SMIM_curated_v2.xml results/dfba`,
   then `python code/scripts/make_model_figures.py results/dfba data/raw/salinibacter_fuentes_carbono_ordenado.csv data/plate/placa_YE_16-23oct_formato_largo.csv`.

6. **Variante sobreidentificada (DDML-F)**: `bash code/run_extra.sh` agrega, con `--extra`, los estimadores
   DDML-F5 (5 instrumentos construidos + Fuller(1)) y DDML-F+ (mas las perturbaciones crudas). Resultados del piloto
   (N=40, 100 replicas) en `results/extra_estimators/`. Es una evaluacion preliminar, no la grilla completa.

7. **Empirical estimate of β₁ on the calibration plate (Section `sec:empirical`)**: open
   `notebooks/empirical_beta1.ipynb` in Jupyter (from `notebooks/` or from the repository root) and run all cells.
   Inputs: `model/iSRU780_fixed.xml` (iSRU780; also on Zenodo, 10.5281/zenodo.24095846), `results/dfba/calibration.csv` and
   `data/plate/placa_YE_16-23oct_formato_largo.csv` (columns `time_h`, `well`, `od_raw`, `condition` =
   `2 g/L` / `7 g/L` / `blank`). It checks the regime of the plate (shadow prices of glycerol and pyruvate),
   builds the simulated instrument (S = 200 draws of η), replays the dFBA along each well's measured trajectory,
   and fits OLS, within-well, 2SLS and DDML-SIV (clustered by well) with the exact Anderson–Rubin set.
   Outputs in `results/empirical/`: `tab_empirical.tex`, `pending_values.csv`, `exclusion_diagnostic.csv`,
   `empirical_panel.csv` (~3 min). The committed notebook contains the outputs on the 16-23 Oct plate.
   Result: first stage strong (F ≈ 57), Anderson-Rubin set [-0.34, -0.07]; the exclusion diagnostic shows that
   yeast-extract concentration changes the raw OD of the medium between 21 and 60 h independently of growth,
   so the instrument is invalid on this plate (blanks are not matched to concentration).
   `python code/scripts/build_empirical_nb.py` (from the root) regenerates the notebook.

8. **Paired-blank plate (08-14 Oct), `notebooks/empirical_beta1_paired.ipynb`**: 15 inoculated wells, each with an
   adjacent uninoculated control of the same medium, yeast extract at 5-15 (column `ye_pct`, treated as g/L).
   Works with the absolute net growth rate, Δ(O_inoc - O_blank)/Δt, so the optical effect of each concentration
   cancels by design. Reports OLS, within-pair, 2SLS, DDML-SIV, the sign-restricted unbiased estimator and the
   exact Anderson-Rubin set, plus an exclusion diagnostic by time window (~6 min). Outputs in
   `results/empirical_paired/`.
9. **Sign-restricted unbiased IV estimator, `notebooks/sign_restricted_iv_sim.ipynb`**: Andrews & Armstrong (2017)
   estimator with the first-stage sign fixed by construction (Cov(X, E[X|J]) >= 0). Exact-normal check and a
   calibrated design (assignment by culture, empirical or AR(1) drift, N = 15/30/60, strong and weak instruments,
   R = 2000). Shared functions in `code/empirical_tools.py`. Outputs in `results/sign_restricted/` (~1 min).

10. **Empirical figure and table, `notebooks/empirical_figure.ipynb`** (after steps 7 and 8): four-panel figure
    `results/empirical_figure/fig_empirical.pdf` (raw OD of the calibration plate; window-by-window reduced form against
    the model's prediction; net trajectories of the paired-blank plate; detectability of the predicted signal by number
    of paired cultures and signal multiplier, with noise resampled from the paired plate) and a joint diagnostic table
    (~10 s).

11. **Figure 1, `notebooks/figure1_regime_map.ipynb`**: regime map of iSRU780 from the dFBA outputs in `results/dfba/`
    (medium depletion, shadow prices over time, shadow price of each substrate before and after the switch with its
    perturbation block, dFBA vs logistic proxy). Writes `results/figures/fig_regime_map.pdf` (~5 s).

12. **Designs where the simulated instrument pays off (Web Appendix I, Web Tables 12-13),
    `notebooks/payoff_scenarios.ipynb`** (or `code/scenarios_extra.py` from the command line): perturbations assigned
    by culture, rho = 0.9, with (a) an interior optimum, X ∝ η exp(-z²), K = 12, N = 20/40/80, and (b) many
    perturbations, X ∝ η exp(z), K = 12/24/48, N = 20/40. Compares OLS, FE-OLS, 2SLS on the raw perturbations,
    DDML-SIV with a learned first stage, and DDML-SIV with the instrument simulated from the model (S = 200),
    correctly specified and misspecified (30% coefficient error). R = 500 per cell for N = 40 and 80, R = 100 for N = 20. Results in `results/scenarios/`
    (`summary.csv` from `code/scripts/summarize_scenarios.py`). Main finding: with an interior optimum the linear
    first stage of 2SLS loses relevance (median F 3-4) and 2SLS is more biased than OLS, while the simulated
    instrument is strong (median F 62-163), centred and covers 0.94-0.95; with K close to N, 2SLS drifts toward
    and beyond OLS (median bias 0.26 -> 0.80 at N = 40) while the simulated instrument stays within 0.02 of the truth. The gain comes from simulating the instrument,
    not from the network.

13. **Table 1 of the manuscript and Web Appendix J (Web Tables 14-16)**: `JOBS=8 REPS=500 bash
    code/run_table1_redesign.sh` and `JOBS=8 REPS=500 bash code/run_block_designs.sh` (both resume from the CSVs),
    then `python code/scripts/summarize_table1.py`, `python code/scripts/summarize_blocks.py` and
    `python code/scripts/make_table1_redesign.py`. Two-block design (6 growth-shifting + 6 regime-shifting
    perturbations), rho = 0.9, T = 50, N = 20/40/80, DDML-SIV with the instrument simulated from the model (S = 200).
    Weak instruments use s_N = C / sqrt(N), with C calibrated for a median F_X near 4 and 10 at N = 40
    (linear 0.55/0.73, nonlinear 0.92/1.23) and C = 0.1414, the original (N T)^(-1/2), as the nearly unidentified
    case. Anderson-Rubin sets are computed from culture sums (Hotelling T^2): projection and subvector
    (Guggenberger et al. 2012), with unboundedness decided exactly from the limit |b1| -> inf. DDML-F (Fuller(1)) is
    reported as an extra row. `code/block_designs.py` removes one block (regime-only, growth-only). Outputs:
    `results/table1/` (`tab_main.tex` is Table 1) and `results/blocks/`. Check: replication 0 of the strong linear
    design at N = 40 reproduces OLS, FE-OLS and 2SLS of `Major_v2.py` exactly.

14. **Table 1, Table 2 and Web Appendix J with the first stage of Section 3.2 (current manuscript)**:
    `JOBS=2 bash code/run_table1_net.sh`, `JOBS=2 bash code/run_plasmode_net.sh` and
    `JOBS=2 bash code/run_block_designs_net.sh` (all resume from the CSVs), then
    `python code/scripts/summarize_table1_net.py` and `python code/scripts/make_table1_net.py`.
    DDML-SIV fits the ReLU network of Equation (6) (adaptive ridge, early stopping, linear fallback) to the
    *simulated* instrument X^cond (average over S draws of the latent state, never X or Y), with inputs
    J = (H*, t/T), inside each cross-fitting fold. Each replication also reports the simulated instrument without
    the network ("raw"), S = 1 and S = 200, the out-of-fold L2 error of the first stage against the exact f0, 2SLS
    with the simulated instrument without cross-fitting, and LIML / Fuller(1) with the twelve raw perturbations.
    `code/fast_net.py` computes the same network fit as `Major_v2.fit_first_stage` with matrix products
    (identical numbers to rounding, about 8 times faster). Outputs in `results/table1_net/`,
    `results/plasmode_net/` and `results/blocks_net/`. Linear growth: 500 replications; nonlinear: 200;
    calibrated design: 200 (N = 15) and 100 (N = 30, 60).

15. **Tables 1-3 of the submitted manuscript (upgraded runs)**: `python code/run_upgraded_all.py MODE REPS JOBS`
    with MODE in `table1_lin` (linear first stage), `table1` (linear and nonlinear), `plasmode` or `scenarios` (defaults REPS = 500, JOBS = 8). Adds Fuller(1) on the
    twelve raw perturbations (Fuller-raw), the unsmoothed simulated instrument with S = 200 (DDML-SIV raw-sim),
    the simulated instrument smoothed by Equation (6) (DDML-SIV smoothed, column `DDML-SIV (Eq6)`), a simulator
    with 30% parameter error and a normal latent law (`mis-Eq6`, `misspecified`), and, in the interior-optimum and
    many-perturbation designs, the ReLU surrogate trained on N_emu = 1000 synthetic media with S = 20
    (`surrogate`). The calibrated design uses the 50-well drift with R = 500. Outputs, one CSV per cell plus
    `summary.csv`, in `results/table1_upgraded/`, `results/plasmode_upgraded/` and `results/scenarios_upgraded/`.
    These summaries are the source of Tables 1-3 of the manuscript in `manuscript/biometrics/`; Panel E of Table 1
    comes from `results/blocks/`.

## Manuscript for Biometrics
`manuscript/biometrics/` holds the manuscript and the Supplementary Materials (sources and compiled PDFs). They
compile with the Biometrics template (`biom.cls`, `biom.bst`, `endrotfloat.sty`, from the journal's author
instructions), placed in the same folder, with TeX Live 2023; newer TeX Live versions break `biom.cls`.

## Known differences between the code and the manuscript
Documented in Web Appendix A ("Implementation of the first stage"):
- `Major_v2.py` and `plasmode_ddml_siv.py` train the first-stage network on the observed `X`; these runs are kept
  for Web Tables 5-9 only. Tables 1-3 of the submitted manuscript come from `run_upgraded_all.py` (step 15),
  which fits the network to the simulated instrument as in Section 3.2. The runs of `table1_net.py` and
  `plasmode_net.py` (step 14) are kept for Web Appendix J and Web Table 17.
- The calibrated design uses the drift of the 50-well calibration plate
  (`data/plate/drift_empirical_plate_16-23oct.csv`), as stated in the manuscript. An earlier version of Table 2
  was computed with `drift_empirical_plate.csv` (30 wells of the 08-14 Oct plate); its empirical-drift rows are
  superseded.
- Weak instruments are scaled by (N T)^(-1/2) (`strength_scale` receives the number of readings).
- The penalty level uses the width M and the number of training readings, with c = 1.1; with q = 14M + 1 parameters
  this equals the theoretical level with an effective constant of 0.90-0.92.
- The penalty is sum_j (lambda_n/n) omega_j theta_j^2 with omega_j = gamma_j/Gamma_j truncated at 50, i.e.
  Upsilon = diag(omega_j^(1/2)) in the manuscript's notation.
- The pilot fit for gamma_j uses 30% of the training readings, not a subsample of cultures.
- In the many-perturbation design the Anderson-Rubin grid of +/-20 Wald standard errors is too narrow; only
  coverage is reported there.
- `Major_v2.py` decides unboundedness of the Anderson-Rubin set on a grid of +/-20 Wald standard errors, which
  counts wide bounded sets as unbounded (Web Tables 5-7). `table1_redesign.py` decides it exactly (Web Appendix J).

## Notes
- Scripts were written with relative paths from the original working folder; if a script cannot find an input,
  pass the path explicitly (all take CLI arguments).
- `data/plate/drift_empirical_plate.csv` comes from the older 8-14 Oct plate and is kept for provenance only.
- Assumptions in the dFBA: Michaelis-Menten uptake (Km 0.1 mM), yeast extract as equimolar amino acids (5 mmol/g),
  OD600 → dry weight 0.4 g/L per unit.
- Manuscript: `manuscript/DDML_SIV_MBS_v4.tex` + `discussion_conclusion_v5.tex` are earlier drafts;
  `manuscript_v6_blue.tex` is the latest (changes of the last rounds in blue); `manuscript_consistent.tex` precedes it; `manuscript_reviewed.tex` has Tables `weak` and 8 regenerated from `results/monte_carlo`.
