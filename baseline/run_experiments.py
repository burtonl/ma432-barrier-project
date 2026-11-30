"""MA 432: Brownian log-price model, two absorbing financial barriers.

Requires: numpy, matplotlib. Run: python run_experiments.py
Outputs: results.csv, volatility_comparison.png, sample_paths.png
The model uses log(S_t/S_0)=sigma W_t, i.e. zero drift in log-price.
This is a mathematical benchmark, not a calibrated trading strategy.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
S0, STOP, TARGET = 100.0, 90.0, 110.0
LOW, HIGH = np.log(STOP / S0), np.log(TARGET / S0)
YEAR_DAYS, HORIZON_YEARS, N_PATHS = 252, 8, 20000
VOLATILITIES = (0.10, 0.20, 0.30)
SEED = 4322026


def theoretical(sigma):
    # Driftless Brownian motion exits [LOW, HIGH].
    p_target = -LOW / (HIGH - LOW)
    mean_time = (-LOW * HIGH) / (sigma ** 2)
    return p_target, mean_time


def simulate(sigma, n_paths=N_PATHS, steps_per_year=YEAR_DAYS, seed=SEED):
    rng = np.random.default_rng(seed)
    x = np.zeros(n_paths)
    hit = np.zeros(n_paths, dtype=np.int8)  # -1 stop, +1 target, 0 unresolved
    hit_time = np.full(n_paths, np.nan)
    dt = 1.0 / steps_per_year
    for step in range(1, HORIZON_YEARS * steps_per_year + 1):
        active = np.flatnonzero(hit == 0)
        if len(active) == 0:
            break
        x[active] += sigma * np.sqrt(dt) * rng.standard_normal(len(active))
        up = active[x[active] >= HIGH]
        down = active[x[active] <= LOW]
        hit[up], hit[down] = 1, -1
        hit_time[up], hit_time[down] = step * dt, step * dt
    resolved = hit != 0
    p, mean = theoretical(sigma)
    return {
        'volatility': sigma, 'paths': n_paths, 'steps_per_year': steps_per_year,
        'target_probability_empirical': float(np.mean(hit[resolved] == 1)) if resolved.any() else np.nan,
        'target_probability_theoretical': p,
        'mean_exit_time_years_empirical': float(np.nanmean(hit_time)),
        'mean_exit_time_years_theoretical': mean,
        'unresolved_fraction': float(np.mean(~resolved)),
        'target_fraction_all_paths': float(np.mean(hit == 1)),
        'stop_fraction_all_paths': float(np.mean(hit == -1)),
    }, hit_time, hit


def main():
    results, samples = [], {}
    for i, sigma in enumerate(VOLATILITIES):
        row, times, outcomes = simulate(sigma, seed=SEED + i)
        results.append(row)
        samples[sigma] = times[np.isfinite(times)]
    with (OUT / 'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader(); writer.writerows(results)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for sigma, times in samples.items():
        ordered = np.sort(times)
        ax.step(ordered, np.arange(1, len(ordered)+1)/N_PATHS,
                where='post', label=f'{sigma:.0%} annual volatility')
    ax.set(xlabel='Years until stop-loss or take-profit is reached',
           ylabel='Fraction of all paths with an exit',
           title='How volatility affects time to hit a price barrier',
           xlim=(0, 4), ylim=(0, 1.02))
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / 'volatility_comparison.png', dpi=180)
    plt.close(fig)

    rng = np.random.default_rng(SEED + 100)
    n_show, n_steps, sigma = 15, YEAR_DAYS, 0.2
    increments = rng.standard_normal((n_show, n_steps))*sigma/np.sqrt(YEAR_DAYS)
    logs = np.column_stack([np.zeros(n_show), np.cumsum(increments, axis=1)])
    prices = S0 * np.exp(logs)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for price in prices:
        crossed = np.flatnonzero((price >= TARGET) | (price <= STOP))
        end = int(crossed[0]) if len(crossed) else n_steps
        ax.plot(np.arange(end+1)/YEAR_DAYS, price[:end+1], alpha=.6, lw=1)
    ax.axhline(TARGET, linestyle='--', color='firebrick', label='Take-profit $110')
    ax.axhline(STOP, linestyle='--', color='darkorange', label='Stop-loss $90')
    ax.set(xlabel='Years', ylabel='Stock price ($)',
           title='Sample simulated stock paths, stopped at first barrier')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(OUT / 'sample_paths.png', dpi=180)
    plt.close(fig)

    for r in results:
        print(f"Vol={r['volatility']:.0%}: P(target)={r['target_probability_empirical']:.4f} "
              f"(theory {r['target_probability_theoretical']:.4f}); "
              f"E[exit]={r['mean_exit_time_years_empirical']:.3f} years "
              f"(theory {r['mean_exit_time_years_theoretical']:.3f}); "
              f"unresolved={r['unresolved_fraction']:.2%}")


if __name__ == '__main__':
    main()
