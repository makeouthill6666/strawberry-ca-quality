"""What the measurements support for a real voyage, and two checks on the models.

    python -m strawberry_ca.voyage

1. Decay on arrival by voyage length, and the day each gas mix reaches a decay limit.
2. Negative control: shuffle the measured values so that gas and day say nothing, then score
   the models the way the contest did (random split of synthetic rows).
3. Lookup baseline for an unseen gas mix: copy the other O2 level at the same CO2 and day.
4. Fruit needed per treatment to tell two decay shares apart.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from . import CONDITIONS, FEATURES
from .augment import augment
from .data import ROOT, load_kim

METRICS = ["decay_pct", "firmness_g", "vitamin_c_mg100g"]
LIMITS = (5, 10, 15, 20)


def decay_points(kim, o2, co2):
    g = kim[(kim.o2_pct == o2) & (kim.co2_pct == co2) & (kim.storage_days > 0)].sort_values("storage_days")
    return np.r_[0, g.storage_days], np.r_[0, g.decay_pct]


def day_reached(kim, o2, co2, limit):
    """First day decay reaches `limit`, linear between measured days; None if it never does."""
    x, y = decay_points(kim, o2, co2)
    if y.max() < limit:
        return None
    i = int(np.argmax(y >= limit))
    return float(x[i - 1] + (limit - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))


def storage_life(kim):
    rows = []
    for o2, co2 in CONDITIONS:
        last = decay_points(kim, o2, co2)[0].max()
        days = {f"{k}%": day_reached(kim, o2, co2, k) for k in LIMITS}
        rows.append({"O2/CO2": f"{o2}/{co2}", **{k: f">{last:.0f}" if v is None else f"{v:.1f}" for k, v in days.items()}})
    return pd.DataFrame(rows)


def _forest():
    return RandomForestRegressor(100, random_state=0, n_jobs=-1)


def random_split_r2(synthetic, metric):
    pred = np.empty(len(synthetic))
    X, y = synthetic[FEATURES], synthetic[metric]
    for a, b in KFold(5, shuffle=True, random_state=42).split(X):
        pred[b] = _forest().fit(X.iloc[a], y.iloc[a]).predict(X.iloc[b])
    return r2_score(y, pred)


def negative_control(kim, repeats=20, seed=1):
    """R2 on shuffled measurements: random split of synthetic rows, and one real point left out."""
    rng, rows = np.random.default_rng(seed), []
    for rep in range(repeats):
        k = kim.copy()
        later = k.index[k.storage_days > 0]
        k.loc[later, METRICS] = k.loc[rng.permutation(later), METRICS].to_numpy()
        synthetic, real = augment(k, seed=rep), k.loc[later]
        for m in METRICS:
            out = [_forest().fit(real.drop(i)[FEATURES], real.drop(i)[m]).predict(real.loc[[i], FEATURES])[0] for i in real.index]
            rows.append(dict(repeat=rep, metric=m, random_split=random_split_r2(synthetic, m), leave_one_point_out=r2_score(real[m], out)))
    return pd.DataFrame(rows)


def lookup_error(kim, metric):
    """Mean absolute error when an unseen CA mix copies the other O2 level at the same CO2 and day."""
    p = kim[kim.co2_pct > 0].pivot_table(index=["co2_pct", "storage_days"], columns="o2_pct", values=metric).dropna()
    return float((p[3] - p[8]).abs().mean())


def fruit_needed(a_pct, b_pct, power=0.8, alpha=0.05):
    """Fruit per treatment for a two-sided test of two decay shares."""
    a, b = a_pct / 100, b_pct / 100
    m = (a + b) / 2
    top = norm.ppf(1 - alpha / 2) * np.sqrt(2 * m * (1 - m)) + norm.ppf(power) * np.sqrt(a * (1 - a) + b * (1 - b))
    return int(np.ceil(top**2 / (a - b) ** 2))


def main():
    kim, out = load_kim(), ROOT / "results"
    life = storage_life(kim)
    control = negative_control(kim)
    life.to_csv(out / "storage_life.csv", index=False)
    control.round(4).to_csv(out / "negative_control.csv", index=False)
    print("Day each mix reaches a decay limit:\n", life.to_string(index=False))
    print("\nNegative control, R2 (median, min, max of 20):")
    print(control.groupby("metric")[["random_split", "leave_one_point_out"]].agg(["median", "min", "max"]).round(2).to_string())
    print("\nLookup error:", {m: round(lookup_error(kim, m), 2) for m in METRICS})
    print("Fruit per treatment, 1.7 against 7.7 % decay:", fruit_needed(1.7, 7.7))


if __name__ == "__main__":
    main()
