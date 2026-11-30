from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Model:
    initial: float = 100.0
    stop: float = 90.0
    target: float = 110.0

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.stop, self.initial, self.target)) or not 0 < self.stop < self.initial < self.target:
            raise ValueError('Require finite 0 < stop < initial < target')

    @property
    def lower(self):
        return math.log(self.stop / self.initial)

    @property
    def upper(self):
        return math.log(self.target / self.initial)

    def theoretical(self, sigma):
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError('sigma must be finite and positive')
        return -self.lower / (self.upper - self.lower), -self.lower * self.upper / sigma**2


def simulate(sigma, n_paths=20000, steps_per_year=252, horizon=8.0, seed=4322026, model=None):
    """Observe independent Brownian paths on a grid plus the exact horizon.

    Outcomes: -1 stop, +1 target, 0 unresolved; unresolved times are NaN.
    Only current states are retained: O(n_paths) memory. No bridge correction.
    """
    model = model or Model()
    model.theoretical(sigma)
    if not isinstance(n_paths, (int, np.integer)) or n_paths <= 0:
        raise ValueError('n_paths must be a positive integer')
    if not isinstance(steps_per_year, (int, np.integer)) or steps_per_year <= 0:
        raise ValueError('steps_per_year must be a positive integer')
    if not math.isfinite(horizon) or horizon <= 0:
        raise ValueError('horizon must be finite and positive')
    rng = np.random.default_rng(seed)
    x = np.zeros(n_paths)
    hit = np.zeros(n_paths, dtype=np.int8)
    times = np.full(n_paths, np.nan)
    previous = 0.0
    for step in range(1, math.ceil(horizon * steps_per_year) + 1):
        active = np.flatnonzero(hit == 0)
        if active.size == 0:
            break
        t = min(step / steps_per_year, horizon)
        x[active] += sigma * np.sqrt(t - previous) * rng.standard_normal(active.size)
        up = active[x[active] >= model.upper]
        down = active[x[active] <= model.lower]
        hit[up], hit[down] = 1, -1
        times[up], times[down] = t, t
        previous = t
    return times, hit


def wilson_interval(successes, total, z=1.959963984540054):
    """95% Wilson binomial interval; undefined if there are no trials."""
    if total == 0:
        return float('nan'), float('nan')
    p = successes / total
    denominator = 1 + z*z/total
    center = (p + z*z/(2*total))/denominator
    radius = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total))/denominator
    return max(0., center-radius), min(1., center+radius)


def summarize(times, hit, sigma, steps_per_year, horizon, seed, model=None):
    model = model or Model()
    resolved = hit != 0
    n, nr, nt = len(hit), int(resolved.sum()), int((hit == 1).sum())
    probability, mean = model.theoretical(sigma)
    estimate = nt/nr if nr else float('nan')
    mean_observed = float(times[resolved].mean()) if nr else float('nan')
    se = float(times[resolved].std(ddof=1)/np.sqrt(nr)) if nr > 1 else float('nan')
    lo, hi = wilson_interval(nt, nr)
    return dict(volatility=sigma, paths=n, steps_per_year=steps_per_year,
                horizon_years=horizon, seed=seed, initial_price=model.initial,
                stop_price=model.stop, target_price=model.target, resolved_count=nr,
                target_count=nt, stop_count=int((hit == -1).sum()), unresolved_count=n-nr,
                target_probability_given_resolved=estimate,
                target_probability_ci95_low=lo, target_probability_ci95_high=hi,
                target_fraction_all_paths=nt/n, stop_fraction_all_paths=float((hit == -1).mean()),
                unresolved_fraction=(n-nr)/n, mean_exit_years_given_resolved=mean_observed,
                mean_exit_years_given_resolved_se=se,
                eventual_target_probability_theory=probability, eventual_mean_exit_years_theory=mean,
                probability_absolute_difference_from_eventual=abs(estimate-probability),
                mean_absolute_difference_from_eventual_years=abs(mean_observed-mean))
