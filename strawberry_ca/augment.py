"""Curve-fit augmentation used in the original contest work, plus a corrected version.

For each storage condition the measured points (with the shared day-0 point) are fitted with
one curve per metric and then sampled once per day with Gaussian noise:

    decay       logistic growth          firmness   exponential decay
    vitamin C   straight line            colour a*  2nd-degree polynomial
    off-flavour linear interpolation between known points

legacy=True reproduces the contest script (data augment.py) as closely as possible:
    - the missing off-flavour value ("no data") is replaced with 0
    - very small noise (decay SD 0.1 %, firmness SD 1 g, ...)
The contest script also had no random seed; here a seed is always used so runs repeat.

legacy=False (corrected):
    - missing values stay missing and are skipped when fitting
    - noise defaults to the same small SDs, but can be scaled with `noise_scale`

Either way the output is SYNTHETIC: every row lies on a curve drawn through at most five
measured points. It adds no information about conditions or days that were not measured.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from . import TARGETS

NOISE_SD = {"decay_pct": 0.1, "firmness_g": 1.0, "vitamin_c_mg100g": 0.2, "color_a": 0.1, "off_flavor": 0.05}


def logistic(x, L, k, x0):
    return L / (1 + np.exp(-k * (x - x0)))


def exp_decay(x, a, b):
    return a * np.exp(-b * x)


def _fit(func, x, y, p0):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            params, _ = curve_fit(func, x, y, p0=p0, maxfev=5000)
        return params
    except (RuntimeError, TypeError, ValueError):
        return None


def _interp(x, y):
    return lambda d: np.interp(d, x, y)


def fit_condition(points, legacy=False):
    """Return {metric: f(day)} for one condition. `points` must include day 0."""
    pts = points.sort_values("storage_days").copy()
    if legacy:
        pts["off_flavor"] = pts["off_flavor"].fillna(0.0)
    curves = {}
    for metric in TARGETS:
        known = pts.dropna(subset=[metric])
        x = known["storage_days"].to_numpy(float)
        y = known[metric].to_numpy(float)
        if metric == "decay_pct":
            p = _fit(logistic, x, y, [max(y.max(), 1.0), 0.1, x.mean()])
            curves[metric] = (lambda d, p=p: logistic(d, *p)) if p is not None else _interp(x, y)
        elif metric == "firmness_g":
            p = _fit(exp_decay, x, y, [y.max(), 0.01])
            curves[metric] = (lambda d, p=p: exp_decay(d, *p)) if p is not None else _interp(x, y)
        elif metric == "vitamin_c_mg100g":
            c = np.polyfit(x, y, 1)
            curves[metric] = lambda d, c=c: np.polyval(c, d)
        elif metric == "color_a":
            c = np.polyfit(x, y, min(2, len(x) - 1))
            curves[metric] = lambda d, c=c: np.polyval(c, d)
        else:  # off_flavor
            curves[metric] = _interp(x, y)
    return curves


def augment(points, samples_per_day=5, seed=0, legacy=False, noise_scale=1.0, conditions=None):
    """Synthetic rows for every condition present in `points` (day 0 is shared).

    points: real measurements including the day-0 row (O2 21 / CO2 0 in the source file).
    conditions: restrict to these (o2, co2) pairs, e.g. the training conditions of a fold.
    """
    rng = np.random.default_rng(seed)
    day0 = points[points.storage_days == 0].iloc[[0]]
    later = points[points.storage_days > 0]
    rows = []
    for (o2, co2), group in later.groupby(["o2_pct", "co2_pct"], sort=True):
        if conditions is not None and (o2, co2) not in conditions:
            continue
        curves = fit_condition(pd.concat([day0, group]), legacy=legacy)
        max_day = int(group.storage_days.max())
        for day in range(max_day + 1):
            base = {m: float(f(day)) for m, f in curves.items()}
            for _ in range(samples_per_day):
                row = {"storage_days": day, "o2_pct": o2, "co2_pct": co2}
                for m, v in base.items():
                    v = v + rng.normal(0, NOISE_SD[m] * noise_scale)
                    if m in ("decay_pct", "off_flavor"):
                        v = max(0.0, v)
                    row[m] = round(v, 2)
                rows.append(row)
    return pd.DataFrame(rows)
