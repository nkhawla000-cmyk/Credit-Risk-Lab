import numpy as np
import pandas as pd

from src import notation as nt
from src import perte_attendue as pa


def test_grade_order_high_score_is_A():
    edges = nt.grade_edges(np.arange(100))
    grades = nt.assign_grade(np.array([0, 99]), edges)
    assert list(grades) == ['E', 'A']


def test_grades_have_equal_size_on_train():
    scores = np.random.default_rng(0).normal(500, 30, 1000)
    g = nt.assign_grade(scores, nt.grade_edges(scores))
    counts = pd.Series(g).value_counts()
    assert counts.min() >= 190 and counts.max() <= 210


def test_psi_zero_when_identical_and_positive_otherwise():
    assert nt.psi([0.2] * 5, [0.2] * 5) == 0
    assert nt.psi([0.2] * 5, [0.4, 0.3, 0.1, 0.1, 0.1]) > 0.1


def test_wilson_interval_contains_rate():
    lo, hi = nt.wilson(6, 120)
    assert lo < 6 / 120 < hi


def test_inversion_detected_but_not_significant_on_small_samples():
    t = pd.DataFrame({'n': [40, 40, 40, 40, 40], 'defauts': [2, 4, 14, 12, 26]}, index=nt.GRADES)
    t['taux_defaut'] = t['defauts'] / t['n']
    inv = nt.inversions(t)
    assert len(inv) == 1 and inv[0]['classes'] == 'C > D' and not inv[0]['significative']


def test_expected_loss_formula_and_cap():
    df = pd.DataFrame({'classe': ['A', 'E'], 'ead': [1000.0, 1000.0]})
    pds = {'A': 0.05, 'E': 0.7}
    el = pa.expected_loss(df, pds, lgd=0.45)
    assert np.isclose(el.iloc[0], 0.05 * 0.45 * 1000)
    stressed = pa.expected_loss(df, pds, lgd=0.45, pd_mult=2.0)
    assert np.isclose(stressed.iloc[1], 1.0 * 0.45 * 1000)   # PD plafonnée à 100 %


def test_policy_acceptance_increases_with_grades():
    df = pd.DataFrame({'classe': list('ABCDE') * 20, 'default': [0, 0, 0, 1, 1] * 20})
    rows = pa.policy_table(df)
    rates = [r['taux_acceptation'] for r in rows]
    assert rates == sorted(rates) and rates[-1] == 1.0
