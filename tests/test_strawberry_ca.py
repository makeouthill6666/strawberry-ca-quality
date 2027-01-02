import numpy as np
import pandas as pd
import pytest

from strawberry_ca import CONDITIONS, TARGETS
from strawberry_ca.augment import augment
from strawberry_ca.data import firmness_pool, load_kim, respiration_q10, with_shared_day0
from strawberry_ca.evaluate import summarise
from strawberry_ca.models import KineticModel, MeanModel
from strawberry_ca.pooled import ArrheniusRetention


@pytest.fixture(scope="module")
def kim():
    return load_kim()


def test_kim_shape(kim):
    assert len(kim) == 28
    assert set(map(tuple, kim[["o2_pct", "co2_pct"]].drop_duplicates().to_numpy())) == set(CONDITIONS)
    # the one missing off-flavour value stays missing
    assert kim.off_flavor.isna().sum() == 1


def test_augment_is_reproducible(kim):
    a, b = augment(kim, seed=3), augment(kim, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 915  # same size as the contest file
    assert not a[TARGETS].isna().any().any()


def test_augment_respects_conditions(kim):
    syn = augment(kim, conditions=[(3, 10)])
    assert set(zip(syn.o2_pct, syn.co2_pct)) == {(3, 10)}


def test_shared_day0(kim):
    d = with_shared_day0(kim)
    assert (d.storage_days == 0).sum() == len(CONDITIONS)


def test_kinetic_recovers_first_order_rate():
    days = np.array([0, 5, 10, 20], float)
    rows = [dict(storage_days=t, o2_pct=o2, co2_pct=co2, q=100 * np.exp(-k * t))
            for (o2, co2), k in [((21, 0), 0.03), ((3, 10), 0.01), ((8, 10), 0.012)] for t in days]
    m = KineticModel(form="exp").fit(pd.DataFrame(rows), "q")
    assert np.exp(m.params[(21, 0)]["logk"]) == pytest.approx(0.03, rel=1e-6)
    X = pd.DataFrame({"storage_days": [10.0], "o2_pct": [3], "co2_pct": [10]})
    assert m.predict(X)[0] == pytest.approx(100 * np.exp(-0.1), rel=1e-6)


def test_kinetic_lag_form():
    t = np.array([0, 4, 8, 12, 16], float)
    df = pd.DataFrame({"storage_days": t, "o2_pct": 21, "co2_pct": 0, "y": 2.0 * np.maximum(0, t - 6)})
    m = KineticModel(form="lag").fit(df, "y")
    assert m.params[(21, 0)]["tau"] == pytest.approx(6.0)
    assert m.params[(21, 0)]["r"] == pytest.approx(2.0)


def test_arrhenius_recovers_q10():
    rows = []
    for T in (0, 5, 10):
        for d in (3, 7, 14):
            k = 0.02 * 3.0 ** ((T - 2) / 10)
            rows.append(dict(temperature_c=T, cold_days=d, days_at_20c=0.0, o2_pct=21, co2_pct=0,
                             retention=np.exp(-k * d)))
    m = ArrheniusRetention().fit(pd.DataFrame(rows))
    assert m.q10 == pytest.approx(3.0, rel=1e-3)


def test_firmness_pool():
    p = firmness_pool()
    assert set(p.study) == {"Kim1998", "Nunes2002"}
    assert (p.retention > 0).all()
    assert set(p.temperature_c) == {2.0, 4.0, 10.0}


def test_respiration_q10_order():
    q = respiration_q10()
    assert q["low"] < q["mid"] < q["high"]


def test_mean_baseline_has_zero_skill():
    df = pd.DataFrame({"protocol": "p", "target": "t", "model": "Mean (no skill)", "train_on": "real points",
                       "o2_pct": 21, "co2_pct": 0, "y_true": [1.0, 2.0, 3.0], "y_pred": [2.0, 2.0, 2.0]})
    s = summarise(df)
    assert s.skill_vs_mean.iloc[0] == pytest.approx(0.0)


def test_gas_mixes_arrive_alike_after_eight_days(kim):
    day8 = kim[(kim.storage_days == 8) & (kim.co2_pct > 0)]
    assert len(day8) == 6 and (day8.decay_pct == 0).all()


def test_day_reached_lies_between_measured_days(kim):
    from strawberry_ca.voyage import day_reached
    assert day_reached(kim, 21, 0, 11.8) == pytest.approx(12)
    assert day_reached(kim, 3, 15, 20) is None
    assert 16 < day_reached(kim, 8, 15, 10) < 24


def test_shuffled_data_still_score_well_on_a_random_split(kim):
    from strawberry_ca.voyage import negative_control
    c = negative_control(kim, repeats=2)
    assert (c.random_split > 0.9).all()
    assert c.leave_one_point_out.median() < 0.3
