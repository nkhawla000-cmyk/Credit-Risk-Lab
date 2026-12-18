"""Classes de risque (A à E) et validation bancaire de la grille de score.

- Les bornes des classes et la PD de chaque classe sont fixées sur l'apprentissage.
- La validation et le test servent seulement à contrôler : ordre des classes,
  calibration (test binomial), stabilité (PSI) et pouvoir discriminant (Gini, KS).

Prérequis : python -m src.scorecard (produit les scores des trois échantillons).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, binomtest, fisher_exact
from sklearn.metrics import roc_auc_score, roc_curve

GRADES = ['A', 'B', 'C', 'D', 'E']   # A = risque le plus faible
SEED = 42
N_BOOT = 2000


def grade_edges(train_scores):
    """Bornes par quintiles du score d'apprentissage (5 classes de même effectif)."""
    q = np.quantile(train_scores, [0.2, 0.4, 0.6, 0.8])
    return [-np.inf] + [float(x) for x in q] + [np.inf]


def assign_grade(scores, edges):
    # Score élevé = risque faible : la classe la plus haute en score devient A.
    idx = np.digitize(scores, edges[1:-1], right=False)   # 0 (score bas) à 4 (score haut)
    return np.array([GRADES[4 - i] for i in idx])


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (c - h, c + h)


def psi(expected_share, actual_share, eps=1e-4):
    e = np.clip(np.asarray(expected_share, float), eps, None)
    a = np.clip(np.asarray(actual_share, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def gini_ks(y, score):
    risk = -np.asarray(score)          # score bas = risque élevé
    auc = roc_auc_score(y, risk)
    fpr, tpr, _ = roc_curve(y, risk)
    return 2 * auc - 1, float(np.max(tpr - fpr))


def bootstrap_gini(y, score, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    score = np.asarray(score)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n):
        s = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(gini_ks(y[s], score[s])[0])
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def grade_table(df, pd_by_grade=None):
    t = df.groupby('classe')['default'].agg(['count', 'sum']).reindex(GRADES, fill_value=0)
    t.columns = ['n', 'defauts']
    t['taux_defaut'] = t['defauts'] / t['n'].replace(0, np.nan)
    t['part_portefeuille'] = t['n'] / t['n'].sum()
    if pd_by_grade is not None:
        t['pd_classe'] = [pd_by_grade[g] for g in GRADES]
        t['defauts_attendus'] = t['n'] * t['pd_classe']
        # Test binomial bilatéral : le nombre de défauts observé est-il compatible avec la PD ?
        t['p_value_binomial'] = [binomtest(int(k), int(n), p).pvalue if n > 0 else np.nan
                                 for k, n, p in zip(t['defauts'], t['n'], t['pd_classe'])]
        # Test de Jeffreys (utilisé en backtesting de PD) : probabilité que la vraie PD soit <= PD estimée
        t['p_value_jeffreys'] = [beta_dist.cdf(p, k + 0.5, n - k + 0.5) if n > 0 else np.nan
                                 for k, n, p in zip(t['defauts'], t['n'], t['pd_classe'])]
    return t


def is_monotonic(rates):
    r = [x for x in rates if not np.isnan(x)]
    return all(a <= b for a, b in zip(r, r[1:]))


def inversions(t):
    """Paires de classes voisines où la classe plus risquée a un taux de défaut plus faible,
    avec le test exact de Fisher : une inversion non significative vient du hasard (petits effectifs)."""
    out = []
    for g1, g2 in zip(GRADES, GRADES[1:]):
        r1, r2 = t.loc[g1, 'taux_defaut'], t.loc[g2, 'taux_defaut']
        if r1 > r2:
            k1, n1, k2, n2 = (int(t.loc[g1, 'defauts']), int(t.loc[g1, 'n']),
                              int(t.loc[g2, 'defauts']), int(t.loc[g2, 'n']))
            p = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]]).pvalue
            out.append({'classes': f'{g1} > {g2}', 'taux': [round(float(r1), 3), round(float(r2), 3)],
                        'p_value_fisher': round(float(p), 3), 'significative': bool(p < 0.05)})
    return out


def run(root='.'):
    root = Path(root)
    rep = root / 'reports'
    tr = pd.read_csv(rep / 'scores_apprentissage.csv')
    va = pd.read_csv(rep / 'scores_validation.csv')
    te = pd.read_csv(rep / 'scores_test.csv')

    edges = grade_edges(tr['score'])
    for d in (tr, va, te):
        d['classe'] = assign_grade(d['score'], edges)

    t_tr = grade_table(tr)
    pd_by_grade = {g: float(t_tr.loc[g, 'taux_defaut']) for g in GRADES}   # PD calibrée sur l'apprentissage
    ci = {g: [round(float(x), 3) for x in wilson(int(t_tr.loc[g, 'defauts']), int(t_tr.loc[g, 'n']))] for g in GRADES}
    t_va = grade_table(va, pd_by_grade)
    t_te = grade_table(te, pd_by_grade)

    gini_tr, ks_tr = gini_ks(tr['default'], tr['score'])
    gini_va, ks_va = gini_ks(va['default'], va['score'])
    gini_te, ks_te = gini_ks(te['default'], te['score'])

    def fmt(t):
        out = {}
        for g in GRADES:
            row = {'n': int(t.loc[g, 'n']), 'defauts': int(t.loc[g, 'defauts']),
                   'taux_defaut': round(float(t.loc[g, 'taux_defaut']), 3),
                   'part_portefeuille': round(float(t.loc[g, 'part_portefeuille']), 3)}
            if 'pd_classe' in t:
                row.update({'defauts_attendus': round(float(t.loc[g, 'defauts_attendus']), 1),
                            'p_value_binomial': round(float(t.loc[g, 'p_value_binomial']), 3),
                            'p_value_jeffreys': round(float(t.loc[g, 'p_value_jeffreys']), 3)})
            out[g] = row
        return out

    bornes = {g: [None if not np.isfinite(lo) else round(lo, 1), None if not np.isfinite(hi) else round(hi, 1)]
              for g, lo, hi in zip(GRADES[::-1], edges[:-1], edges[1:])}
    report = {
        'methode': '5 classes de risque par quintiles du score d\'apprentissage ; PD par classe = taux de défaut observé en apprentissage',
        'bornes_score_par_classe': {g: bornes[g] for g in GRADES},
        'pd_par_classe': {g: round(pd_by_grade[g], 3) for g in GRADES},
        'intervalle_confiance_95_pd': ci,
        'apprentissage': fmt(t_tr), 'validation': fmt(t_va), 'test': fmt(t_te),
        'ordre_des_classes_respecte': {
            'apprentissage': is_monotonic(t_tr['taux_defaut'].tolist()),
            'validation': is_monotonic(t_va['taux_defaut'].tolist()),
            'test': is_monotonic(t_te['taux_defaut'].tolist())},
        'inversions': {'validation': inversions(t_va), 'test': inversions(t_te)},
        'calibration_test': {
            'defauts_attendus': round(float(t_te['defauts_attendus'].sum()), 1),
            'defauts_observes': int(t_te['defauts'].sum()),
            'classes_rejetees_binomial_5pct': [g for g in GRADES if t_te.loc[g, 'p_value_binomial'] < 0.05]},
        'discrimination': {
            'apprentissage': {'gini': round(gini_tr, 4), 'ks': round(ks_tr, 4)},
            'validation': {'gini': round(gini_va, 4), 'ks': round(ks_va, 4)},
            'test': {'gini': round(gini_te, 4), 'ks': round(ks_te, 4),
                     'gini_ic95_bootstrap': bootstrap_gini(te['default'], te['score'])}},
        'stabilite_psi': {
            'classes_apprentissage_vs_validation': round(psi(t_tr['part_portefeuille'], t_va['part_portefeuille']), 4),
            'classes_apprentissage_vs_test': round(psi(t_tr['part_portefeuille'], t_te['part_portefeuille']), 4),
            'lecture': 'PSI < 0,10 : stable ; 0,10 à 0,25 : à surveiller ; > 0,25 : instable'},
        'remarque': ("Le jeu German Credit contient 30 % de mauvais payeurs par construction : les PD sont donc bien plus "
                     "élevées que dans un portefeuille bancaire réel et devraient être recalibrées sur le taux de défaut "
                     "observé de la banque."),
    }
    for name, d in (('apprentissage', tr), ('validation', va), ('test', te)):
        d.to_csv(rep / f'scores_{name}.csv', index=False)
    (rep / 'notation_validation.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, ensure_ascii=False))
