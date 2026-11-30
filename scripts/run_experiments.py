"""Run reproducible synthetic barrier experiments and save tables and figures."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
os.environ.setdefault('MPLCONFIGDIR', '/tmp/ma432-matplotlib')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ma432_barriers import Model, simulate, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', type=int, default=20000)
    parser.add_argument('--steps-per-year', type=int, nargs='+', default=[252, 1008, 2520])
    parser.add_argument('--volatilities', type=float, nargs='+', default=[.1, .2, .3])
    parser.add_argument('--horizon', type=float, default=8.)
    parser.add_argument('--seed', type=int, default=4322026)
    parser.add_argument('--initial', type=float, default=100.)
    parser.add_argument('--stop', type=float, default=90.)
    parser.add_argument('--target', type=float, default=110.)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'results')
    args = parser.parse_args()
    model = Model(args.initial, args.stop, args.target)
    if args.seed < 0:
        parser.error('seed must be nonnegative')
    tables, figures = args.output/'tables', args.output/'figures'
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    rows, samples, messages = [], {}, []
    for j, grid in enumerate(args.steps_per_year):
        for i, sigma in enumerate(args.volatilities):
            seed = args.seed + j*len(args.volatilities) + i
            times, hit = simulate(sigma, args.paths, grid, args.horizon, seed, model)
            row = summarize(times, hit, sigma, grid, args.horizon, seed, model)
            rows.append(row)
            samples[grid, sigma] = times
            message = (f"sigma={sigma:.0%}, grid={grid}/year: target | resolved={row['target_probability_given_resolved']:.5f} "
                       f"[95% Wilson {row['target_probability_ci95_low']:.5f}, {row['target_probability_ci95_high']:.5f}]; "
                       f"target/all={row['target_fraction_all_paths']:.5f}; unresolved={row['unresolved_count']}/{args.paths}; "
                       f"mean | resolved={row['mean_exit_years_given_resolved']:.6f} years "
                       f"(eventual continuous theory={row['eventual_mean_exit_years_theory']:.6f})")
            print(message, flush=True)
            messages.append(message)
    with (tables/'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (tables/'summary.txt').write_text('\n'.join(messages)+'\n')
    metadata = dict(parameters={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                    python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__,
                    rng='numpy default_rng / PCG64', seed_rule='base + grid_index * number_of_volatilities + volatility_index',
                    sample_seed=args.seed+100, data='Synthetic model simulations, not historical backtesting')
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})

    def save(fig, name, caption):
        fig.text(.5, .015, caption, ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .065, 1, 1))
        fig.savefig(figures/f'{name}.png', dpi=240)
        fig.savefig(figures/f'{name}.pdf')
        plt.close(fig)

    grid = args.steps_per_year[0]
    sigma = args.volatilities[min(1,len(args.volatilities)-1)]
    rng = np.random.default_rng(args.seed+100)
    duration = min(1., args.horizon)
    ts = np.minimum(np.arange(1, int(np.ceil(duration*grid))+1)/grid, duration)
    prices = model.initial*np.exp(np.column_stack([np.zeros(15), np.cumsum(
        rng.standard_normal((15,len(ts)))*sigma*np.sqrt(np.diff(np.r_[0,ts])), axis=1)]))
    fig, ax = plt.subplots(figsize=(8,5))
    for price in prices:
        crossed = np.flatnonzero((price >= model.target)|(price <= model.stop))
        end = crossed[0] if crossed.size else len(ts)
        ax.plot(np.r_[0,ts][:end+1],price[:end+1],lw=1,alpha=.7)
    ax.axhline(model.target, color='#b22222',ls='--',label=f'Target ${model.target:g}')
    ax.axhline(model.stop, color='#cc7700',ls='--',label=f'Stop ${model.stop:g}')
    ax.set(xlabel='Time (years)',ylabel='Simulated stock price ($)',title='Paths stopped at the first observed barrier crossing')
    ax.legend(); ax.grid(alpha=.2)
    save(fig,'sample_paths',f'Synthetic Brownian log prices; sigma={sigma:.0%}; {grid} observations/year; 15 paths; seed={args.seed+100}.')

    fig, ax = plt.subplots(figsize=(8,5))
    for sigma in args.volatilities:
        times = samples[grid,sigma]
        ordered = np.sort(times[np.isfinite(times)])
        ax.step(np.r_[0,ordered,args.horizon],np.r_[0,np.arange(1,len(ordered)+1)/args.paths,len(ordered)/args.paths],where='post',label=f'sigma={sigma:.0%}')
    ax.set(xlabel='Observed exit time (years)',ylabel='Fraction of all simulated paths exited',title='Exit-time cumulative distributions',xlim=(0,args.horizon),ylim=(0,1.02))
    ax.legend(); ax.grid(alpha=.2)
    save(fig,'exit_time_cdf',f'Synthetic simulations; {grid} observations/year; n={args.paths:,} per volatility. Unresolved paths stay in denominator.')

    fig, ax = plt.subplots(figsize=(8,5))
    for grid in args.steps_per_year:
        subset = [r for r in rows if r['steps_per_year']==grid]
        ax.errorbar([r['volatility'] for r in subset],[r['mean_exit_years_given_resolved'] for r in subset],
                    yerr=[1.96*r['mean_exit_years_given_resolved_se'] for r in subset],fmt='o-',capsize=4,label=f'{grid}/year: mean | resolved')
    sigmas = np.array(sorted(args.volatilities))
    ax.plot(sigmas,[model.theoretical(s)[1] for s in sigmas],'k--',label='Continuous eventual mean')
    ax.set(xlabel='Annualized volatility (sigma)',ylabel='Mean exit time (years)',title='Monitoring resolution and mean exit time')
    ax.legend(); ax.grid(alpha=.2)
    save(fig,'mean_exit_comparison',f'Synthetic simulations; n={args.paths:,}/cell; cap={args.horizon:g} years. Bars: approximate 95% conditional mean intervals (±1.96 SE).')

    fig, ax = plt.subplots(figsize=(8,5))
    for sigma in args.volatilities:
        subset = [r for r in rows if r['volatility']==sigma]
        p = np.array([r['target_probability_given_resolved'] for r in subset])
        ax.errorbar([r['steps_per_year'] for r in subset],p,yerr=[p-np.array([r['target_probability_ci95_low'] for r in subset]),np.array([r['target_probability_ci95_high'] for r in subset])-p],fmt='o-',capsize=4,label=f'sigma={sigma:.0%}')
    ax.axhline(model.theoretical(args.volatilities[0])[0],color='black',ls='--',label='Continuous eventual probability')
    ax.set(xlabel='Observations per year',ylabel='P(target first | resolved by horizon)',title='Target-hit estimates and Monte Carlo uncertainty')
    ax.legend(); ax.grid(alpha=.2)
    save(fig,'target_probability',f'Synthetic simulations; n={args.paths:,}/cell; 95% Wilson intervals. Intervals exclude monitoring and censoring bias.')


if __name__ == '__main__':
    main()
