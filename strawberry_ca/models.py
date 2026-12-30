"""Models compared in this repo.

Every model has fit(train, target) and predict(X), where train has storage_days, o2_pct,
co2_pct and the target column, and X has the three feature columns.

Baselines
    MeanModel        predicts the training mean (anything worse than this has no skill)
    DaysOnlyModel    quadratic in storage days, ignores the gas mix
    LinearModel      ordinary least squares on days, O2, CO2 (the contest's "OLS")
    KineticModel     shelf-life kinetics: one curve shape per metric, fitted per condition,
                     with the curve parameters of an unseen gas mix interpolated linearly
                     from O2 and CO2 (see below)

Machine learning
    LightGBM, random forest, XGBoost, with settings suited to tens of rows (the library
    defaults need at least 20 rows per leaf, which on 28 points means a single leaf).
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from . import FEATURES

# Curve shape for each metric (q0 = shared day-0 value, t = storage days):
#   exp:  q = q0 * exp(-k t)                       firmness, vitamin C (first-order loss)
#   lag:  q = r * max(0, t - tau)                  decay, off-flavour (nothing, then a steady rise)
#   quad: q = q0 + b1 t + b2 t^2                   colour a* (reddens, then darkens)
KINETIC_FORM = {"firmness_g": "exp", "vitamin_c_mg100g": "exp", "decay_pct": "lag",
                "off_flavor": "lag", "color_a": "quad", "retention": "exp"}

# Time can only make decay/off-flavour worse and firmness/vitamin C lower.
# The contest code also forced decay to rise with O2 and fall with CO2 ([1, 1, -1]); the data
# contradict the CO2 part (20 % CO2 has the highest decay), so gas effects are unconstrained here.
MONOTONE = {"decay_pct": [1, 0, 0], "firmness_g": [-1, 0, 0], "vitamin_c_mg100g": [-1, 0, 0],
            "off_flavor": [1, 0, 0], "color_a": [0, 0, 0]}
CONTEST_MONOTONE = {"decay_pct": [1, 1, -1], "firmness_g": [-1, 0, 0], "vitamin_c_mg100g": [-1, 0, 0],
                    "off_flavor": [1, 0, 0], "color_a": [-1, 0, 0]}


class _Sk:
    """Thin wrapper so sklearn-style models share the interface."""

    def __init__(self, make, features=FEATURES):
        self.make, self.features = make, features

    def fit(self, train, target):
        data = train.dropna(subset=[target])
        self.model = self.make(target).fit(data[self.features], data[target])
        return self

    def predict(self, X):
        return self.model.predict(X[self.features])


class MeanModel:
    def fit(self, train, target):
        self.value = float(train[target].dropna().mean())
        return self

    def predict(self, X):
        return np.full(len(X), self.value)


class DaysOnlyModel:
    def fit(self, train, target):
        d = train.dropna(subset=[target])
        t = d.storage_days.to_numpy(float)
        self.c = np.polyfit(t, d[target].to_numpy(float), 2)
        return self

    def predict(self, X):
        return np.polyval(self.c, X.storage_days.to_numpy(float))


def LinearModel():
    return _Sk(lambda t: LinearRegression())


def LightGBMModel(seed=0, contest=False):
    if contest:  # library defaults + contest constraints, as in the original 44444.py
        return _Sk(lambda t: LGBMRegressor(random_state=seed, verbose=-1,
                                           monotone_constraints=CONTEST_MONOTONE[t]))
    return _Sk(lambda t: LGBMRegressor(random_state=seed, verbose=-1, n_estimators=300, learning_rate=0.05,
                                       num_leaves=7, min_child_samples=3, min_data_in_bin=1,
                                       monotone_constraints=MONOTONE.get(t)))


def RandomForestModel(seed=0):
    return _Sk(lambda t: RandomForestRegressor(n_estimators=300, min_samples_leaf=1, random_state=seed))


def XGBoostModel(seed=0):
    return _Sk(lambda t: XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                      random_state=seed, objective="reg:squarederror"))


# ---------------------------------------------------------------- kinetic baseline

def _fit_exp(t, y, q0):
    ok = y > 0
    t, z = t[ok], np.log(y[ok] / q0)
    k = -np.sum(t * z) / max(np.sum(t * t), 1e-9)
    return {"logk": np.log(max(k, 1e-5))}


def _fit_lag(t, y, q0):
    best = None
    for tau in np.arange(0, max(t.max(), 1), 0.5):
        x = np.maximum(0, t - tau)
        if not np.any(x > 0):
            continue
        r = max(0.0, float(np.sum(x * y) / np.sum(x * x)))
        sse = float(np.sum((y - r * x) ** 2))
        if best is None or sse < best[0] - 1e-12:
            best = (sse, r, tau)
    if best is None:
        return {"r": 0.0, "tau": 0.0}
    return {"r": best[1], "tau": best[2]}


def _fit_quad(t, y, q0):
    A = np.column_stack([t, t * t]) if len(t) >= 2 else t[:, None]
    coef, *_ = np.linalg.lstsq(A, y - q0, rcond=None)
    b1, b2 = (coef[0], coef[1]) if len(coef) == 2 else (coef[0], 0.0)
    return {"b1": float(b1), "b2": float(b2)}


_FITTERS = {"exp": _fit_exp, "lag": _fit_lag, "quad": _fit_quad}


def _curve(form, p, q0, t):
    if form == "exp":
        return q0 * np.exp(-np.exp(p["logk"]) * t)
    if form == "lag":
        return max(p["r"], 0.0) * np.maximum(0, t - max(p["tau"], 0.0))
    return q0 + p["b1"] * t + p["b2"] * t * t


class KineticModel:
    """Two-stage shelf-life model.

    Stage 1: fit the metric's curve (KINETIC_FORM) separately for each training condition,
             anchored at the shared day-0 value.
    Stage 2: for a gas mix that was not in training, each curve parameter is predicted with a
             straight line in O2 and CO2 fitted across the training conditions.
    Known conditions use their own stage-1 parameters.
    """

    def __init__(self, form=None):
        self.form = form

    def fit(self, train, target):
        form = self.form or KINETIC_FORM[target]
        d = train.dropna(subset=[target])
        self._form = form
        self.q0 = float(d.loc[d.storage_days == 0, target].mean()) if (d.storage_days == 0).any() else float(d[target].max())
        later = d[d.storage_days > 0]
        self.params = {}
        for (o2, co2), g in later.groupby(["o2_pct", "co2_pct"]):
            self.params[(o2, co2)] = _FITTERS[form](g.storage_days.to_numpy(float), g[target].to_numpy(float), self.q0)
        keys = list(self.params)
        names = list(self.params[keys[0]])
        G = np.array([[1.0, o2, co2] for o2, co2 in keys])
        self.coef = {}
        for n in names:
            v = np.array([self.params[k][n] for k in keys])
            if len(keys) >= 3:
                self.coef[n], *_ = np.linalg.lstsq(G, v, rcond=None)
            else:
                self.coef[n] = np.array([v.mean(), 0.0, 0.0])
        return self

    def params_for(self, o2, co2):
        if (o2, co2) in self.params:
            return self.params[(o2, co2)]
        return {n: float(c @ [1.0, o2, co2]) for n, c in self.coef.items()}

    def predict(self, X):
        out = np.empty(len(X))
        for i, (t, o2, co2) in enumerate(X[FEATURES].to_numpy(float)):
            out[i] = _curve(self._form, self.params_for(o2, co2), self.q0, t)
        return out


def model_zoo(seed=0):
    """name -> (factory, needs_real_points)."""
    return {
        "Mean (no skill)": (MeanModel, True),
        "Days only": (DaysOnlyModel, True),
        "Linear (OLS)": (LinearModel, True),
        "Kinetic": (KineticModel, True),
        "LightGBM": (lambda: LightGBMModel(seed), False),
        "Random forest": (lambda: RandomForestModel(seed), False),
        "XGBoost": (lambda: XGBoostModel(seed), False),
    }
