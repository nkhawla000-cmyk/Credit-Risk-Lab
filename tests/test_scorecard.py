import numpy as np
import pandas as pd

from src import scorecard as sc


def test_woe_sign_and_iv():
    # Classe A : 90 bons / 10 mauvais ; classe B : 50 bons / 50 mauvais
    bins = pd.Series(['A'] * 100 + ['B'] * 100)
    y = pd.Series([0] * 90 + [1] * 10 + [0] * 50 + [1] * 50)
    t = sc.woe_table(bins, y)
    assert t.loc['A', 'woe'] > 0 > t.loc['B', 'woe']   # A est la classe la moins risquée
    assert t['iv_classe'].sum() > 0.1


def test_points_scale():
    # +PDO points quand la cote bons/mauvais double
    s1 = sc.OFFSET + sc.FACTOR * np.log(50)
    s2 = sc.OFFSET + sc.FACTOR * np.log(100)
    assert round(s1) == sc.BASE_SCORE
    assert round(s2 - s1) == sc.PDO


def test_small_numeric_bins_are_merged():
    x = pd.Series(list(range(100)) + [1000])        # une valeur extrême isolée
    y = pd.Series([0] * 101)
    edges = sc.merge_small_numeric(x, y, [-np.inf, 20, 40, 60, 80, 99, np.inf])
    counts = pd.cut(x, bins=edges, include_lowest=True).value_counts()
    assert counts.min() >= sc.MIN_SHARE * len(x)
