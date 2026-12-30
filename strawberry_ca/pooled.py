"""Cross-study test on firmness retention (F / F0).

Data: Kim 1998 ('Yeobong', 2 °C, 7 atmospheres) + Nunes et al. 2002 ('Chandler', 4 and 10 °C,
air or 5 % O2 + 15 % CO2, two maturities, some samples with one extra day at 20 °C).

Models
    Mean, Days only            baselines
    Kinetic (Q10 fitted)       ln(F/F0) = -[k_T * cold_days + k_20 * days_at_20c]
                               k_T = k_2C * Q10 ** ((T - 2) / 10) * exp(c_ca)   (CA only in cold)
                               k_2C, Q10 and the CA effects are fitted (Q10 kept in [1, 10]).
                               CA effect: one term for 10-15 % CO2, one for >= 20 % CO2; a term is
                               set to 0 when the training data hold no such atmosphere.
    Kinetic (Q10 = respiration) same, but Q10 fixed from the UC Davis respiration rates at 0 and
                               10 °C (about 4.7), so temperature behaviour does not depend on the
                               few training temperatures.
    LightGBM, Random forest    features: temperature, cold days, days at 20 °C, O2, CO2
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import least_squares
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from .data import firmness_pool, respiration_q10
from .evaluate import _boot_ci

POOL_FEATURES = ["temperature_c", "cold_days", "days_at_20c", "o2_pct", "co2_pct"]
T_REF = 2.0


def _ca_flags(df):
    return np.column_stack([((df.co2_pct >= 10) & (df.co2_pct < 20)).to_numpy(float),
                            (df.co2_pct >= 20).to_numpy(float)])


class ArrheniusRetention:
    def __init__(self, q10=None):
        self.fixed_q10 = q10

    def _k(self, p, T, flags):
        lnk, lnq10, c1, c2 = p
        return np.exp(lnk + lnq10 * (T - T_REF) / 10 + flags @ np.array([c1, c2]))

    def _pred(self, p, df):
        flags = _ca_flags(df)
        k_cold = self._k(p, df.temperature_c.to_numpy(float), flags)
        k_20 = self._k(p, np.full(len(df), 20.0), np.zeros_like(flags))
        return np.exp(-(k_cold * df.cold_days.to_numpy(float) + k_20 * df.days_at_20c.to_numpy(float)))

    def fit(self, train, target="retention"):
        flags = _ca_flags(train)
        has = flags.any(axis=0)
        fixed_lnq10 = None if self.fixed_q10 is None else np.log(self.fixed_q10)

        def unpack(x):
            lnk, rest = x[0], list(x[1:])
            lnq10 = fixed_lnq10 if fixed_lnq10 is not None else rest.pop(0)
            c1 = rest.pop(0) if has[0] else 0.0
            c2 = rest.pop(0) if has[1] else 0.0
            return np.array([lnk, lnq10, c1, c2])

        x0 = [np.log(0.01)] + ([] if fixed_lnq10 is not None else [np.log(3.0)]) + [0.0] * int(has.sum())
        lo = [-12] + ([] if fixed_lnq10 is not None else [0.0]) + [-5] * int(has.sum())
        hi = [2] + ([] if fixed_lnq10 is not None else [np.log(10)]) + [5] * int(has.sum())
        y = train[target].to_numpy(float)
        res = least_squares(lambda x: self._pred(unpack(x), train) - y, x0, bounds=(lo, hi))
        self.p = unpack(res.x)
        return self

    @property
    def q10(self):
        return float(np.exp(self.p[1]))

    def predict(self, X):
        return self._pred(self.p, X)


class _Mean:
    def fit(self, train, target="retention"):
        self.v = train[target].mean()
        return self

    def predict(self, X):
        return np.full(len(X), self.v)


class _DaysOnly:
    def fit(self, train, target="retention"):
        t, y = train.total_days.to_numpy(float), np.log(train[target].to_numpy(float))
        self.k = -np.sum(t * y) / np.sum(t * t)
        return self

    def predict(self, X):
        return np.exp(-self.k * X.total_days.to_numpy(float))


class _Tree:
    def __init__(self, make):
        self.make = make

    def fit(self, train, target="retention"):
        self.m = self.make().fit(train[POOL_FEATURES], train[target])
        return self

    def predict(self, X):
        return self.m.predict(X[POOL_FEATURES])


def pool_models(seed=0, q10_resp=None):
    q10_resp = q10_resp or respiration_q10()["mid"]
    return {
        "Mean (no skill)": _Mean,
        "Days only": _DaysOnly,
        "Kinetic (Q10 fitted)": ArrheniusRetention,
        "Kinetic (Q10 = respiration)": lambda: ArrheniusRetention(q10=q10_resp),
        "LightGBM": lambda: _Tree(lambda: LGBMRegressor(random_state=seed, verbose=-1, n_estimators=300,
                                                         learning_rate=0.05, num_leaves=7, min_child_samples=3,
                                                         min_data_in_bin=1, monotone_constraints=[-1, -1, -1, 0, 0])),
        "Random forest": lambda: _Tree(lambda: RandomForestRegressor(n_estimators=300, random_state=seed)),
    }


SPLITS = {
    "Leave one study out": lambda d: d.study,
    "Leave one temperature out": lambda d: d.temperature_c.map("{:g} C".format),
    "Leave one cell out": lambda d: d.cell,
}


def pooled_predictions(pool=None, seed=0):
    pool = firmness_pool() if pool is None else pool
    rows = []
    for split, key in SPLITS.items():
        groups = key(pool)
        for g in groups.unique():
            test, train = pool[groups == g], pool[groups != g]
            for name, factory in pool_models(seed).items():
                m = factory().fit(train)
                for (_, r), p in zip(test.iterrows(), m.predict(test)):
                    rows.append(dict(protocol=split, held_out=g, model=name, study=r.study, cell=r.cell,
                                     temperature_c=r.temperature_c, y_true=r.retention, y_pred=float(p)))
    return pd.DataFrame(rows)


def summarise_pooled(preds):
    out = []
    for (split, model), g in preds.groupby(["protocol", "model"]):
        err = (g.y_true - g.y_pred).abs() * 100
        lo, hi = _boot_ci(err, g.cell)
        out.append(dict(protocol=split, model=model, n=len(g), r2=r2_score(g.y_true, g.y_pred),
                        mae_pts=err.mean(), mae_lo=lo, mae_hi=hi))
    return pd.DataFrame(out)


def fitted_q10(pool=None):
    pool = firmness_pool() if pool is None else pool
    m = ArrheniusRetention().fit(pool)
    return m.q10, m.p
