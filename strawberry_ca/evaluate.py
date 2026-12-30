"""Evaluation protocols for the Kim (1998) data.

contest           what the contest code did: augment all 28 points, then score models with a
                  random 5-fold split (44444.py) or a random 80/20 split (ppt model) of the
                  synthetic rows. Near-copies of each test row sit in the training folds.
group_synthetic   the same synthetic rows, but one whole storage condition is held out.
loco              leave one condition out, scored only on that condition's REAL points:
                  "can the model say anything about a gas mix it has not seen?"
lopo              leave one real point out (its condition stays in training, minus that point):
                  "can the model fill in a day that was not measured?" For augmented training the
                  curves are refitted without the held-out point, so nothing leaks.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from . import CONDITIONS, FEATURES, TARGETS
from .augment import augment
from .data import with_shared_day0
from .models import LightGBMModel, RandomForestModel, XGBoostModel, model_zoo


# ------------------------------------------------------------------ contest reproduction

def contest_scores(kim, seeds=range(10)):
    """Random-split R² on synthetic data, averaged over augmentation seeds."""
    rows = []
    for s in seeds:
        syn = augment(kim, seed=s, legacy=True)
        kf = KFold(5, shuffle=True, random_state=42)
        models = {"LightGBM (contest settings)": LightGBMModel(42, contest=True),
                  "Random forest": RandomForestModel(42), "XGBoost": XGBoostModel(42)}
        for t in TARGETS:
            for name, m in models.items():
                pred = np.empty(len(syn))
                for tr, te in kf.split(syn):
                    m.fit(syn.iloc[tr], t)
                    pred[te] = m.predict(syn.iloc[te])
                rows.append(dict(seed=s, protocol="Random 5-fold on synthetic", model=name, target=t,
                                 r2=r2_score(syn[t], pred), mae=mean_absolute_error(syn[t], pred)))
            tr, te = train_test_split(syn, test_size=0.2, random_state=42)
            m = LightGBMModel(42, contest=True).fit(tr, t)
            p = m.predict(te)
            rows.append(dict(seed=s, protocol="Random 80/20 on synthetic", model="LightGBM (contest settings)",
                             target=t, r2=r2_score(te[t], p), mae=mean_absolute_error(te[t], p)))
            ols = sm.OLS(syn[t], sm.add_constant(syn[FEATURES])).fit()
            rows.append(dict(seed=s, protocol="In-sample (no hold-out)", model="Linear (OLS)", target=t,
                             r2=ols.rsquared, mae=mean_absolute_error(syn[t], ols.fittedvalues)))
            # Same synthetic rows, whole condition held out
            pred, true = [], []
            for c in CONDITIONS:
                test = syn[(syn.o2_pct == c[0]) & (syn.co2_pct == c[1])]
                train = syn.drop(test.index)
                m = LightGBMModel(42, contest=True).fit(train, t)
                pred.extend(m.predict(test)), true.extend(test[t])
            rows.append(dict(seed=s, protocol="Leave-one-condition-out on synthetic", model="LightGBM (contest settings)",
                             target=t, r2=r2_score(true, pred), mae=mean_absolute_error(true, pred)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ honest protocols

def _train_sets(real_train, conditions, seed, aug_noise):
    """Real training points (day 0 copied to each training condition) and their augmentation."""
    real = with_shared_day0(real_train, conditions)
    syn = augment(real_train, seed=seed, conditions=conditions, noise_scale=aug_noise)
    return real, syn


def _run(models, real, syn, test, t, tag, rows, seed):
    for name, (factory, real_only) in models.items():
        variants = [("real points", real)] if real_only else [("real points", real), ("augmented", syn)]
        for train_on, train in variants:
            m = factory().fit(train, t)
            for (_, r), p in zip(test.iterrows(), m.predict(test)):
                rows.append(dict(**tag, model=name, train_on=train_on, target=t, seed=seed,
                                 o2_pct=r.o2_pct, co2_pct=r.co2_pct, storage_days=r.storage_days,
                                 y_true=r[t], y_pred=float(p)))


def loco_predictions(kim, seed=0, aug_noise=1.0):
    rows, later = [], kim[kim.storage_days > 0]
    models = model_zoo(seed)
    for held in CONDITIONS:
        is_held = (later.o2_pct == held[0]) & (later.co2_pct == held[1])
        train_conds = [c for c in CONDITIONS if c != held]
        real_train = pd.concat([kim[kim.storage_days == 0], later[~is_held]])
        real, syn = _train_sets(real_train, train_conds, seed, aug_noise)
        for t in TARGETS:
            test = later[is_held].dropna(subset=[t])
            _run(models, real, syn, test, t, {"protocol": "Leave one condition out"}, rows, seed)
    return pd.DataFrame(rows)


def lopo_predictions(kim, seed=0, aug_noise=1.0):
    rows, later = [], kim[kim.storage_days > 0]
    models = model_zoo(seed)
    for idx in later.index:
        real_train = kim.drop(index=idx)
        test_row = kim.loc[[idx]]
        real, syn = _train_sets(real_train, CONDITIONS, seed, aug_noise)
        for t in TARGETS:
            test = test_row.dropna(subset=[t])
            if test.empty:
                continue
            _run(models, real, syn, test, t, {"protocol": "Leave one point out"}, rows, seed)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ summaries

def _boot_ci(err, clusters, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    err, clusters = np.asarray(err), np.asarray(clusters)
    ids = np.unique(clusters)
    by = {c: err[clusters == c] for c in ids}
    stats = []
    for _ in range(n):
        pick = rng.choice(ids, len(ids), replace=True)
        stats.append(np.mean(np.concatenate([by[c] for c in pick])))
    return np.percentile(stats, [2.5, 97.5])


def summarise(preds, cluster_by_condition=True):
    """R², MAE (with a 95 % bootstrap interval) and skill versus the mean baseline."""
    out = []
    keys = ["protocol", "target", "model", "train_on"]
    for key, g in preds.groupby(keys):
        err = np.abs(g.y_true - g.y_pred)
        cl = (g.o2_pct.astype(str) + "/" + g.co2_pct.astype(str)) if cluster_by_condition else np.arange(len(g))
        lo, hi = _boot_ci(err, cl)
        out.append(dict(zip(keys, key), n=len(g), r2=r2_score(g.y_true, g.y_pred), mae=err.mean(),
                        mae_lo=lo, mae_hi=hi))
    df = pd.DataFrame(out)
    base = df[df.model == "Mean (no skill)"].set_index(["protocol", "target"]).mae
    df["skill_vs_mean"] = 1 - df.mae / df.set_index(["protocol", "target"]).index.map(base)
    return df
