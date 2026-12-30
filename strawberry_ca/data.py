"""Data loading.

kim1998_yeobong.csv
    28 points for 'Yeobong' strawberries at 2 °C (Kim et al., 1998). The values were read
    approximately (marked "~" in the original working sheet), most likely from the paper's
    figures, so treat each value as +/- a few units. Day 0 is the initial quality measured
    once before storage; we assume it applies to every storage condition.

literature/literature_values.csv
    Values read from tables and text of other published studies (see docs/data_sources.md).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import CONDITIONS, TARGETS

ROOT = Path(__file__).resolve().parent.parent
KIM_PATH = ROOT / "data" / "kim1998_yeobong.csv"
LIT_PATH = ROOT / "data" / "literature" / "literature_values.csv"


def load_kim(path=None):
    df = pd.read_csv(path or KIM_PATH)
    for c in df.columns:
        if c not in ("source", "cultivar"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def initial_values(kim):
    """Day-0 quality (shared starting point of every condition)."""
    row = kim[kim.storage_days == 0].iloc[0]
    return {t: float(row[t]) for t in TARGETS}


def with_shared_day0(points, conditions=None):
    """Copy the day-0 row to every storage condition in `conditions` (default: all 7)."""
    conditions = conditions or CONDITIONS
    day0 = points[points.storage_days == 0].iloc[[0]]
    later = points[points.storage_days > 0]
    copies = []
    for o2, co2 in conditions:
        r = day0.copy()
        r["o2_pct"], r["co2_pct"] = o2, co2
        copies.append(r)
    return pd.concat(copies + [later], ignore_index=True)


def load_literature(path=None):
    return pd.read_csv(path or LIT_PATH)


def firmness_pool(kim=None, lit=None):
    """Firmness retention (F / F0) from studies that report an initial value.

    Rows: Kim 1998 (2 °C, 7 atmospheres) and Nunes et al. 2002 ('Chandler', 4 and 10 °C,
    air vs 5% O2 + 15% CO2, two maturities). Nunes rows measured after an extra day at
    20 °C get days_at_20c = 1. Firmness units differ between studies (g vs N), so only the
    ratio to the initial value is comparable.
    """
    kim = load_kim() if kim is None else kim
    lit = load_literature() if lit is None else lit
    rows = []
    f0 = float(kim.loc[kim.storage_days == 0, "firmness_g"].iloc[0])
    for _, r in kim[kim.storage_days > 0].iterrows():
        rows.append(dict(study="Kim1998", group_id="Kim1998 Yeobong", temperature_c=2.0,
                         o2_pct=r.o2_pct, co2_pct=r.co2_pct, cold_days=r.storage_days,
                         days_at_20c=0.0, retention=r.firmness_g / f0))
    n = lit[(lit.study_key == "Nunes2002_Chandler") & (lit.metric == "firmness")]
    for cultivar, sub in n.groupby("cultivar"):
        f0n = float(sub.loc[sub.storage_day == 0, "value"].iloc[0])
        for _, r in sub[sub.storage_day > 0].iterrows():
            shelf = "+ 1 d at 20" in r.location_in_paper
            rows.append(dict(study="Nunes2002", group_id=f"Nunes2002 {cultivar}",
                             temperature_c=float(r.temperature_c), o2_pct=r.o2_pct,
                             co2_pct=r.co2_pct, cold_days=r.storage_day - (1 if shelf else 0),
                             days_at_20c=1.0 if shelf else 0.0, retention=r.value / f0n))
    df = pd.DataFrame(rows)
    df["total_days"] = df.cold_days + df.days_at_20c
    df["ca"] = (df.co2_pct >= 10).astype(int)
    df["cell"] = (df.group_id + " | " + df.temperature_c.map("{:g} C".format) + " | "
                  + df.o2_pct.map("{:g}".format) + "/" + df.co2_pct.map("{:g}".format))
    return df.reset_index(drop=True)


def respiration_q10(lit=None):
    """Q10 implied by the UC Davis respiration ranges at 0 and 10 °C (low, mid, high)."""
    lit = load_literature() if lit is None else lit
    uc = lit[lit.study_key == "UCDavis_ProduceFacts"]

    def val(metric, t):
        return float(uc[(uc.metric == metric) & (uc.temperature_c == t)].value.iloc[0])

    lo0, hi0 = val("respiration_rate_low", 0), val("respiration_rate_high", 0)
    lo10, hi10 = val("respiration_rate_low", 10), val("respiration_rate_high", 10)
    mid = ((lo10 + hi10) / 2) / ((lo0 + hi0) / 2)
    return {"low": lo10 / hi0, "mid": mid, "high": hi10 / lo0}
