# MA 432 Brownian motion financial barrier study

## Research question
For a stock whose log price follows driftless Brownian motion, how does annualized volatility affect the chance and time of hitting a $90 stop-loss or $110 take-profit, starting at $100?

## Model
X(t) = log(S(t)/100) = sigma W(t). The barriers in log-space are L=log(0.9), U=log(1.1).

Under continuous monitoring, the eventual probability of hitting the upper barrier first is -L/(U-L), and the mean time to hit either barrier is -L*U/sigma^2 years. These formulas are for zero **log-price** drift and eventual exits, NOT finite-horizon probabilities. Simulated daily monitoring approximates continuous monitoring and introduces a small discretization bias. The eight-year simulation cap leaves very few unresolved paths (check results.csv).

## Run
Install Python packages numpy and matplotlib; execute `python run_experiments.py`.
It produces `results.csv`, `volatility_comparison.png`, and `sample_paths.png`.

## Work division
Person A: formulate model and derive/explain hitting probability and expected exit time using first-step ideas / differential equations; interpret model assumptions and financial relevance.
Person B: run and audit simulation, produce results table and figures, conduct sensitivity analysis and compare theoretical values, write methods and findings.
Jointly: verify calculations, interpret limitations, write final report yourselves and disclose any AI help.

## Next extension (only if time)
Compare daily vs weekly monitoring using common random shocks or test effect of nonzero log drift. Don't promise both.
