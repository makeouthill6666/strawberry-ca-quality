"""Run every analysis and write results/ and docs/figures/.

    python -m strawberry_ca            # full run (a few minutes)
    python -m strawberry_ca --quick    # 1 seed, for a fast check
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import CONDITIONS, LABELS, TARGETS
from .data import ROOT, firmness_pool, load_kim, respiration_q10, with_shared_day0
from .evaluate import contest_scores, loco_predictions, lopo_predictions, summarise
from .models import KineticModel, LightGBMModel
from .pooled import ArrheniusRetention, pooled_predictions, summarise_pooled


def _loco_curves(kim, factory, seed=0):
    later = kim[kim.storage_days > 0]
    out = {}
    for t in ["firmness_g", "decay_pct"]:
        frames = []
        for held in CONDITIONS:
            keep = ~((later.o2_pct == held[0]) & (later.co2_pct == held[1]))
            train = with_shared_day0(pd.concat([kim[kim.storage_days == 0], later[keep]]),
                                     [c for c in CONDITIONS if c != held])
            m = factory().fit(train, t)
            days = np.arange(0, 29)
            X = pd.DataFrame({"storage_days": days, "o2_pct": held[0], "co2_pct": held[1]})
            X["pred"] = m.predict(X)
            frames.append(X)
        out[t] = pd.concat(frames)
    return out


def _table(df, index, columns, values, fmt="{:.2f}"):
    p = df.pivot_table(index=index, columns=columns, values=values)
    p = p.reindex(columns=[c for c in TARGETS if c in p.columns] or p.columns)
    head = "| " + " | ".join([index if isinstance(index, str) else " / ".join(index)] +
                             [LABELS.get(c, c) for c in p.columns]) + " |"
    lines = [head, "|" + "---|" * (len(p.columns) + 1)]
    for idx, row in p.iterrows():
        name = idx if isinstance(idx, str) else " / ".join(map(str, idx))
        lines.append("| " + " | ".join([name] + [fmt.format(v) for v in row]) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="strawberry_ca")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--figures", default=str(ROOT / "docs" / "figures"))
    ap.add_argument("--quick", action="store_true", help="one seed only")
    a = ap.parse_args(argv)
    out, figs = Path(a.out), Path(a.figures)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    seeds = [0] if a.quick else [0, 1, 2]

    kim = load_kim()
    print("1/4 Contest-style scores (random splits of synthetic data)")
    contest = contest_scores(kim, seeds=seeds if a.quick else range(10))
    contest.to_csv(out / "contest_style_scores.csv", index=False)
    contest_mean = contest.groupby(["protocol", "model", "target"], as_index=False)[["r2", "mae"]].mean()

    print("2/4 Honest scores on the real points (leave one condition / one point out)")
    preds = pd.concat([loco_predictions(kim, seed=s) for s in seeds] + [lopo_predictions(kim, seed=s) for s in seeds])
    preds.to_csv(out / "kim1998_predictions.csv", index=False)
    per_seed = pd.concat([summarise(preds[preds.seed == s]).assign(seed=s) for s in seeds])
    honest = per_seed.groupby(["protocol", "target", "model", "train_on"], as_index=False).agg(
        n=("n", "first"), r2=("r2", "mean"), r2_min=("r2", "min"), r2_max=("r2", "max"),
        mae=("mae", "mean"), mae_lo=("mae_lo", "mean"), mae_hi=("mae_hi", "mean"),
        skill_vs_mean=("skill_vs_mean", "mean"))
    honest.to_csv(out / "kim1998_honest_scores.csv", index=False)
    ca_only = summarise(preds[(preds.seed == 0) & (preds.protocol == "Leave one condition out") & (preds.o2_pct != 21)])
    ca_only.to_csv(out / "kim1998_loco_ca_only.csv", index=False)

    print("3/4 Cross-study firmness test (Kim 1998 + Nunes 2002)")
    pool = firmness_pool()
    pool.to_csv(out / "firmness_pool.csv", index=False)
    pp = pooled_predictions(pool)
    pp.to_csv(out / "firmness_pool_predictions.csv", index=False)
    pooled = summarise_pooled(pp)
    pooled.to_csv(out / "firmness_pool_scores.csv", index=False)
    q10 = respiration_q10()
    fit_all = ArrheniusRetention().fit(pool)
    fit_nunes = ArrheniusRetention().fit(pool[pool.study == "Nunes2002"])
    resp_model = ArrheniusRetention(q10=q10["mid"]).fit(pool)

    print("4/4 Figures and summary")
    from .plots import plot_condition_fits, plot_evaluation_gap, plot_pooled
    rf = "Random forest"
    gap = pd.concat([
        contest_mean[(contest_mean.protocol == "Random 5-fold on synthetic") & (contest_mean.model == rf)]
        .assign(setting="Contest method: random 5-fold on synthetic rows"),
        honest[(honest.protocol == "Leave one point out") & (honest.model == rf) & (honest.train_on == "augmented")]
        .assign(setting="Leave one real point out (fill in an unmeasured day)"),
        honest[(honest.protocol == "Leave one condition out") & (honest.model == rf) & (honest.train_on == "augmented")]
        .assign(setting="Leave one condition out (an unseen gas mix)"),
    ])[["setting", "target", "r2"]]
    gap.to_csv(out / "evaluation_gap.csv", index=False)
    plot_evaluation_gap(gap, figs / "evaluation_gap.png")
    plot_condition_fits(kim, {"Kinetic model": _loco_curves(kim, KineticModel),
                              "LightGBM (real points)": _loco_curves(kim, LightGBMModel)},
                        figs / "loco_curves.png")
    plot_pooled(pool, resp_model, figs / "firmness_cross_study.png")

    def pick(protocol, models, train_on=None):
        d = honest[(honest.protocol == protocol) & honest.model.isin(models)]
        if train_on:
            d = d[d.train_on == train_on]
        d = d.copy()
        d["row"] = d.model + " (" + d.train_on + ")"
        return d

    zoo = ["Mean (no skill)", "Days only", "Linear (OLS)", "Kinetic", "LightGBM", "Random forest", "XGBoost"]
    md = ["# Results (generated by `python -m strawberry_ca`)", "",
          f"Seeds: {seeds}. MAE is in each metric's own unit; lower is better.", "",
          "## 1. Contest-style scores (R², random splits of 915 synthetic rows, mean of seeds)", "",
          _table(contest_mean.assign(row=contest_mean.protocol + " / " + contest_mean.model), "row", "target", "r2"),
          "", "## 2. Leave one real point out (R²)", "",
          _table(pick("Leave one point out", zoo), "row", "target", "r2"),
          "", "MAE:", "", _table(pick("Leave one point out", zoo), "row", "target", "mae"),
          "", "## 3. Leave one condition out (R²)", "",
          _table(pick("Leave one condition out", zoo), "row", "target", "r2"),
          "", "MAE:", "", _table(pick("Leave one condition out", zoo), "row", "target", "mae"),
          "", "Leave one condition out, CA mixes only (air control not held out), seed 0, MAE:", "",
          _table(ca_only.assign(row=ca_only.model + " (" + ca_only.train_on + ")"), "row", "target", "mae"),
          "", "## 4. Cross-study firmness retention (MAE in percentage points, 95 % bootstrap interval)", "",
          "| Split | Model | MAE | 95 % interval | R² |", "|---|---|---|---|---|"]
    for _, r in pooled.iterrows():
        md.append(f"| {r.protocol} | {r.model} | {r.mae_pts:.1f} | {r.mae_lo:.1f}-{r.mae_hi:.1f} | {r.r2:.2f} |")
    folds = pp[pp.protocol != "Leave one cell out"].assign(err=lambda d: (d.y_true - d.y_pred).abs() * 100)
    folds = folds.pivot_table(index=["protocol", "held_out"], columns="model", values="err").round(1)
    folds.to_csv(out / "firmness_pool_by_fold.csv")
    md += ["", "MAE (percentage points) for each held-out study or temperature:", "",
           "| Split / held out | " + " | ".join(folds.columns) + " |", "|" + "---|" * (len(folds.columns) + 1)]
    for (split, held), row in folds.iterrows():
        md.append(f"| {split} / {held} | " + " | ".join(f"{v:.1f}" for v in row) + " |")
    md += ["", f"Q10 implied by UC Davis respiration ranges (0 vs 10 °C): low {q10['low']:.1f}, "
               f"mid {q10['mid']:.1f}, high {q10['high']:.1f}.",
           f"Q10 of firmness loss fitted on Nunes 2002 alone (4 and 10 °C): {fit_nunes.q10:.1f}.",
           f"Q10 fitted on both studies together: {fit_all.q10:.1f} (pulled down by the cultivar difference).", ""]
    (out / "summary.md").write_text("\n".join(md))
    print(f"Done. See {out / 'summary.md'}")


if __name__ == "__main__":
    main()
