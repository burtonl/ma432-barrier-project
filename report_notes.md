# Computational report notes for student review

## Methodology

We simulate X_t=log(S_t/S0)=sigma W_t with S0=100, stop=90, target=110, zero log-price drift and annualized volatility. Independent normal increments have standard deviation sigma*sqrt(dt). Active paths stop at their first observed crossing; crossing overshoots are retained. Memory is linear in path count. We do not interpolate first crossings or apply Brownian bridge corrections. For non-grid horizons the last increment uses the remaining duration.

The continuous, eventual benchmarks are P(target first)=-l/(u-l)=0.5250418623166554 and E[tau]=-l*u/sigma^2. These are supplied mathematical benchmarks; their derivation and theoretical justification remain Person A's responsibility. E[S_t]=S0 exp(sigma^2 t/2), so the model does not have zero expected stock return.

Each of nine cells uses 20,000 independent paths, an eight-year cap, and one of 252, 1008, 2520 observations/year. Seeds range from 4322026 through 4322034 in grid-major order. The sample-path illustration uses 4322126. The original baseline was rerun before the finer-grid experiment, and its CSV matches the supplied CSV exactly (see results/tables/baseline_verification.txt). Original materials remain in baseline/.

## Actual findings

The following means are conditional on resolution by eight years, in years:

| Annualized sigma | Continuous eventual mean | 252/year | 1008/year | 2520/year |
|---|---:|---:|---:|---:|
| 10% | 1.004193 | 1.073796 | 1.043166 | 1.028676 |
| 20% | 0.251048 | 0.293283 | 0.271336 | 0.260640 |
| 30% | 0.111577 | 0.138174 | 0.125244 | 0.119568 |

Higher volatility produces faster exits, consistent with inverse-square theoretical mean scaling. The positive mean differences shrink at each refinement in this run, but remain nonzero at the finest grid. Discrete monitoring misses between-observation crossings, producing delayed observed exits. Conditional censoring and sampling variability also contribute to the differences.

Finest-grid target-first estimates among resolved paths are 0.519926, 0.525450, and 0.519350 for 10%, 20%, and 30% volatility respectively. Their 95% Wilson intervals are approximately [0.5130, 0.5269], [0.5185, 0.5324], and [0.5124, 0.5263]. Every interval in the nine-cell table includes the eventual continuous benchmark 0.525042. This is compatible with the benchmark, not proof that discrete or conditional probabilities equal it. Probability errors are not monotone in resolution.

At 10% volatility there were 5, 1, and 1 unresolved paths for the three grids: 0.025%, 0.005%, and 0.005%. Other cells had no observed unresolved paths. A zero count does not establish zero unresolved probability. For example, the daily 10% conditional target probability is 0.521430 while the target fraction of all paths is 0.521300. These statistics have different denominators and estimands.

## Statistics and figures

The tidy CSV includes counts, target/all, stop/all, unresolved fractions, conditional target probabilities with Wilson intervals, conditional means with standard errors, and absolute differences from continuous eventual benchmarks. Wilson intervals describe binomial sampling error conditional on the number resolved. Mean error bars are approximate normal intervals using 1.96 sample standard errors. Neither accounts for discretization or censoring bias; intervals are pointwise, not simultaneous multiple-comparison intervals.

The exit-time CDF uses all 20,000 paths in its denominator and extends through the full horizon. It therefore does not renormalize unresolved paths away. Sample paths stop at the first observed crossing, which may overshoot a barrier. Mean comparisons and probability comparisons show all grids. All four figures are supplied as 240-dpi PNG and vector PDF, with labels, legends, and synthetic-data captions.

## Validation and reproducibility

11 pytest tests passed, including reference formula values, probability bounds and sigma independence, inverse-square means, deterministic seeds, exclusive outcomes, exit-time bounds, unresolved-only handling, fractional final steps, input validation, Wilson reference values, and a separate 30,000-path empirical sanity/resolution check. The latter uses five-standard-error allowances and does not require strict Monte Carlo monotonicity. A first test run revealed only a floating-point endpoint assertion (0.9999999999999999 versus 1); the test now uses a numerical tolerance.

Runtime: Python 3.13.5, NumPy 2.5.5, Matplotlib 3.11.2, pytest 9.2.0. Full pinned dependencies are in requirements.txt; commands and output names are in README.md, and run settings are in results/metadata.json. No path-count reduction was needed. The runner prints and saves the actual results. The saved test log records the completed passing run.

## Limitations and division of work

This is a constant-volatility Brownian model with no log drift, not a calibrated stock model. It ignores costs, spread, liquidity, overnight gaps, and jumps. Continuous mathematics differs from discrete monitoring. Finite-horizon conditional means must not be called unbiased infinite-horizon estimates. Monte Carlo variation remains even at 20,000 paths per cell. No results are market observations, historical backtests, or evidence of trading performance.

Person A handles model derivation/verification, first-passage and Markov-process connections, and theory. Person B reviews the simulations, tests, figures, and numerical interpretation. Both students should check results and write their own final report.

AI-use disclosure: Codex inspected the supplied starter and requirements, implemented the package, CLI, tests, figures and documentation, executed the baseline and resolution studies, and drafted these computational notes. Students must review this AI-assisted work; it does not substitute for their mathematical derivations or final report prose.
