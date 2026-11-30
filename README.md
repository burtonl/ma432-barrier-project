# Brownian motion and first-passage barriers

Computational component of the MA 43200 group project. All results are synthetic model simulations, not historical backtesting or trading-performance results.

## Model

`X_t = log(S_t/S0) = sigma W_t`, with standard Brownian motion, annualized sigma, and time in years. Defaults are S0=$100, stop=$90, target=$110. Set `l=log(90/100)`, `u=log(110/100)`, and `tau=inf{t>=0: X_t not in (l,u)}`. For continuous monitoring and eventual exit:

- `P(X_tau=u) = -l/(u-l) = 0.5250418623166554`.
- `E[tau] = -l*u/sigma^2` years.

These are not finite-horizon formulas. Zero log-price drift does **not** mean zero expected stock return: `E[S_t]=S0*exp(sigma^2*t/2)`. Mathematical derivations and their verification belong to Person A; simulation checks do not replace them.

## Reproduce

From this project directory (the completed run uses the environment in the parent directory):

```sh
python3 -m venv ../.venv
../.venv/bin/python -m pip install -r requirements.txt
../.venv/bin/python scripts/run_experiments.py
../.venv/bin/python -m pytest -q
```

Use `scripts/run_experiments.py` as the project entry point. It uses the package under `src/ma432_barriers/` directly, so no editable installation is required. `pyproject.toml` also supports package installation. Redundant root-level starter files were removed; the original supplied files are retained once in `baseline/` for provenance. That archive is not required to run the completed project. To rerun the historical baseline separately, use `MPLCONFIGDIR=/tmp/ma432-matplotlib ../.venv/bin/python baseline/run_experiments.py` (this refreshes the archived baseline outputs).

Defaults: 20,000 paths per cell; sigmas 0.10, 0.20, 0.30; grids 252, 1008, 2520 observations/year; horizon 8 years; base seed 4322026. Each cell uses base seed + grid index × number of volatilities + volatility index. Sample paths use seed 4322126. Distinct streams are used across cells, not coupled paths. NumPy default_rng uses PCG64. Exact runtime versions and parameters are saved in `results/metadata.json`; `requirements.txt` freezes installed dependencies.

```sh
../.venv/bin/python scripts/run_experiments.py --paths 20000 --steps-per-year 252 1008 2520 --volatilities 0.1 0.2 0.3 --horizon 8 --seed 4322026 --initial 100 --stop 90 --target 110 --output results
```

## Outputs

- `results/tables/results.csv`: tidy cell-level counts, conditional target probabilities and Wilson 95% intervals, fractions of all paths, conditional mean exit times and standard errors, eventual theory, and absolute differences from theory.
- `results/tables/summary.txt`: readable experiment summary.
- `results/tables/baseline_rerun.txt`: original baseline run log.
- `results/tables/test_results.txt`: captured pytest results.
- `results/metadata.json`: exact run configuration and runtime versions.
- `results/figures/sample_paths.{png,pdf}`: 15 synthetic stopped paths.
- `results/figures/exit_time_cdf.{png,pdf}`: first requested grid, all-path denominator and full horizon.
- `results/figures/mean_exit_comparison.{png,pdf}`: conditional mean with approximate 95% sampling intervals vs eventual theory.
- `results/figures/target_probability.{png,pdf}`: conditional target probabilities with Wilson intervals across grids.
- `report_notes.md`: methodology, actual numerical findings, limitations and AI-use disclosure for student review.

## Interpretation and validation

Simulation advances only active paths with independent `sigma*sqrt(dt)*Z` increments, retaining O(number of paths) state. It observes exits at grid times; a fractional final step ends exactly at the horizon. No Brownian bridge correction is used. An outcome is +1 (target), -1 (stop), or 0 (unresolved); unresolved times are NaN.

Target probability among resolved paths is conditional on observed exit by the cap. Target/all is a finite-horizon observed-event fraction. The mean among resolved is conditional, not an unbiased estimate of the eventual continuous mean. Absolute differences compare different estimands when censoring or grid effects matter. Wilson intervals cover binomial sampling uncertainty conditional on the resolved count; mean intervals use ±1.96 sample standard errors. Neither covers monitoring bias. An observed zero unresolved count does not prove zero censoring probability.

Tests check independent reference values, inverse-square scaling, seed reproducibility, valid outcomes/times, partial steps, unresolved-only cases, invalid input, Wilson values, and a 30,000-path empirical sanity/resolution comparison with generous uncertainty allowances. Finite-sample errors are not required to decrease monotonically with grid refinement.

Constant volatility, zero log drift, discrete observation versus continuous theory, finite horizons, and sampling uncertainty limit the model. Trading costs, liquidity, overnight gaps and jumps are omitted. This project does not establish a profitable strategy.

Person A owns mathematical derivations and theoretical discussion. Person B owns simulation review and numerical interpretation. Students should review the code and findings and write the final report themselves; Codex assistance is disclosed in `report_notes.md`.
