"""Grille de score bancaire (scorecard) : discrétisation, WoE, IV et points.

Méthode classique des équipes de risque de crédit :
1. découper chaque variable en classes (sur l'échantillon d'apprentissage seulement) ;
2. calculer le Weight of Evidence (WoE) de chaque classe et l'Information Value (IV)
   de chaque variable ;
3. garder les variables assez discriminantes (IV >= 0,02) ;
4. estimer une régression logistique sur les WoE ;
5. convertir le modèle en points : chaque client reçoit un score lisible.

Même découpage 60/20/20 et même graine que src/train.py pour comparer les modèles.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from src.data import load_data, MODEL_FEATURES, MODEL_NUMERIC

SEED = 42
N_BINS = 5            # nombre de classes visé pour les variables numériques
MIN_SHARE = 0.05      # une classe doit contenir au moins 5 % de l'apprentissage
IV_MIN = 0.02         # en dessous, la variable n'apporte presque rien
P_MAX = 0.05          # seuil de significativité des coefficients (élimination descendante)
# Mise à l'échelle des points (convention répandue) :
# 600 points pour une cote de 50 bons pour 1 mauvais, +20 points quand la cote double.
BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20

# Libellés lisibles des codes UCI (documentation du jeu German Credit, montants en DM).
LIBELLES = {
    'A11': 'compte courant < 0 DM', 'A12': 'compte courant 0 à 200 DM', 'A13': 'compte courant >= 200 DM',
    'A14': 'pas de compte courant',
    'A30': 'aucun crédit ou tous remboursés', 'A31': 'crédits de cette banque tous remboursés',
    'A32': 'crédits en cours remboursés à temps', 'A33': 'retards de paiement passés',
    'A34': 'compte critique ou crédits ailleurs',
    'A40': 'voiture neuve', 'A41': "voiture d'occasion", 'A42': 'mobilier ou équipement', 'A43': 'radio ou télévision',
    'A44': 'électroménager', 'A45': 'réparations', 'A46': 'études', 'A48': 'reconversion', 'A49': 'activité professionnelle',
    'A410': 'autre objet',
    'A61': 'épargne < 100 DM', 'A62': 'épargne 100 à 500 DM', 'A63': 'épargne 500 à 1 000 DM',
    'A64': 'épargne >= 1 000 DM', 'A65': 'épargne inconnue ou nulle',
    'A71': 'sans emploi', 'A72': "emploi depuis moins d'1 an", 'A73': 'emploi depuis 1 à 4 ans',
    'A74': 'emploi depuis 4 à 7 ans', 'A75': 'emploi depuis 7 ans ou plus',
    'A101': 'aucun', 'A102': 'co-emprunteur', 'A103': 'garant',
    'A121': 'bien immobilier', 'A122': 'épargne logement ou assurance vie', 'A123': 'voiture ou autre bien',
    'A124': 'aucun bien connu',
    'A141': 'autre crédit dans une banque', 'A142': 'autre crédit en magasin', 'A143': 'aucun autre crédit',
    'A151': 'locataire', 'A152': 'propriétaire', 'A153': 'logé gratuitement',
    'A171': 'sans emploi, non qualifié', 'A172': 'non qualifié', 'A173': 'employé qualifié',
    'A174': 'cadre ou indépendant', 'A191': 'pas de téléphone', 'A192': 'téléphone',
    'autres': 'autres (petites catégories regroupées)',
}
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


def split(df):
    idx = np.arange(len(df))
    train_idx, temp_idx = train_test_split(idx, test_size=0.40, random_state=SEED,
                                           stratify=df['default'])
    valid_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=SEED,
                                           stratify=df.iloc[temp_idx]['default'])
    return df.iloc[train_idx], df.iloc[valid_idx], df.iloc[test_idx]


MAX_DISCRETE = 10     # variable numérique à peu de valeurs (ex. nombre de personnes à charge)


def numeric_edges(x):
    """Bornes de classes calculées sur l'apprentissage.

    - peu de valeurs distinctes : une classe par valeur (bornes au milieu de deux valeurs) ;
    - sinon : quantiles (N_BINS classes de même effectif environ).
    """
    values = np.sort(np.unique(x))
    if len(values) <= MAX_DISCRETE:
        cuts = (values[:-1] + values[1:]) / 2
    else:
        cuts = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)))[1:-1]
    return [-np.inf] + [float(c) for c in cuts] + [np.inf]


def assign_bins(series, var, rules):
    if var in MODEL_NUMERIC:
        edges = rules[var]
        return pd.cut(series, bins=edges, right=True, include_lowest=True).astype(str)
    mapping = rules[var]
    return series.map(lambda v: mapping.get(v, 'autres'))


def woe_table(bins, y):
    """WoE = ln(part des bons / part des mauvais) ; IV = somme((bons - mauvais) x WoE)."""
    t = pd.DataFrame({'bin': bins, 'bad': y}).groupby('bin', observed=True)['bad'].agg(['count', 'sum'])
    t.columns = ['n', 'mauvais']
    t['bons'] = t['n'] - t['mauvais']
    # Lissage de 0,5 pour éviter ln(0) dans une classe sans mauvais ou sans bons.
    good = (t['bons'] + 0.5) / (t['bons'].sum() + 0.5 * len(t))
    bad = (t['mauvais'] + 0.5) / (t['mauvais'].sum() + 0.5 * len(t))
    t['taux_mauvais'] = t['mauvais'] / t['n']
    t['woe'] = np.log(good / bad)
    t['iv_classe'] = (good - bad) * t['woe']
    return t


def merge_small_numeric(x, y, edges):
    """Fusionne les classes trop petites avec leur voisine (sur l'apprentissage)."""
    edges = list(edges)
    while len(edges) > 3:
        counts = pd.cut(x, bins=edges, include_lowest=True).value_counts(sort=False)
        small = [i for i, c in enumerate(counts) if c < MIN_SHARE * len(x)]
        if not small:
            break
        i = small[0]
        # retirer la borne qui sépare la petite classe de sa voisine
        del edges[i + 1 if i < len(counts) - 1 else i]
    return edges


def fit_rules(train):
    y = train['default']
    rules = {}
    for var in MODEL_FEATURES:
        x = train[var]
        if var in MODEL_NUMERIC:
            rules[var] = merge_small_numeric(x, y, numeric_edges(x))
        else:
            share = x.value_counts(normalize=True)
            rules[var] = {cat: (cat if share[cat] >= MIN_SHARE else 'autres') for cat in share.index}
    return rules


def run(data_path='data/german.data', root='.'):
    root = Path(root)
    (root / 'reports').mkdir(parents=True, exist_ok=True)
    df = load_data(data_path)
    train, valid, test = split(df)
    y_tr = train['default']
    rules = fit_rules(train)

    # 1) WoE et IV sur l'apprentissage
    tables, iv = {}, {}
    for var in MODEL_FEATURES:
        t = woe_table(assign_bins(train[var], var, rules), y_tr)
        tables[var] = t
        iv[var] = float(t['iv_classe'].sum())
    iv_s = pd.Series(iv).sort_values(ascending=False)

    def force(v):
        return ('inutile' if v < 0.02 else 'faible' if v < 0.1 else
                'moyen' if v < 0.3 else 'fort')

    # 2) Sélection des variables (IV) puis régression logistique sur les WoE
    selected = [v for v in iv_s.index if iv_s[v] >= IV_MIN]

    def woe_matrix(part):
        cols = {}
        for var in selected:
            b = assign_bins(part[var], var, rules)
            cols[var] = b.map(tables[var]['woe']).fillna(0.0)  # classe inconnue -> neutre
        return pd.DataFrame(cols, index=part.index)

    # Régression logistique sur les WoE, avec élimination descendante :
    # on retire une à une les variables non significatives (p > 0,05), sur l'apprentissage seulement.
    removed_pvalue = []
    while True:
        X_tr = woe_matrix(train)
        model = sm.Logit(y_tr, sm.add_constant(X_tr)).fit(disp=0)
        pvals = model.pvalues.drop('const')
        if pvals.max() <= P_MAX or len(selected) == 1:
            break
        worst = pvals.idxmax()
        removed_pvalue.append({'variable': worst, 'p_value': round(float(pvals[worst]), 3)})
        selected = [v for v in selected if v != worst]
    # Avec WoE = ln(bons/mauvais), un coefficient doit être négatif (plus de WoE = moins de risque).
    wrong_sign = [v for v in selected if model.params[v] > 0]
    if wrong_sign:
        selected = [v for v in selected if v not in wrong_sign]
        X_tr = woe_matrix(train)
        model = sm.Logit(y_tr, sm.add_constant(X_tr)).fit(disp=0)
    X_va, X_te = woe_matrix(valid), woe_matrix(test)
    Xc = sm.add_constant(X_tr).values
    vif = {v: round(float(variance_inflation_factor(Xc, i + 1)), 2) for i, v in enumerate(selected)}
    corr = X_tr.corr().abs().where(~np.eye(len(selected), dtype=bool)).max().max()

    # 3) Conversion en points
    beta = {v: float(model.params[v]) for v in selected}
    alpha = float(model.params['const'])
    n = len(selected)
    rows = []
    for var in selected:
        for b, r in tables[var].iterrows():
            pts = -(beta[var] * r['woe'] + alpha / n) * FACTOR + OFFSET / n
            rows.append({'variable': var, 'classe': b, 'libelle': LIBELLES.get(b, b), 'n_apprentissage': int(r['n']),
                         'taux_mauvais': round(float(r['taux_mauvais']), 3),
                         'woe': round(float(r['woe']), 3), 'points': int(round(pts))})
    grid = pd.DataFrame(rows)

    def score(part, X):
        logit_bad = alpha + X.values @ np.array([beta[v] for v in selected])
        return OFFSET - FACTOR * logit_bad, 1 / (1 + np.exp(-logit_bad))

    def perf(y, p):
        auc = roc_auc_score(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        return {'roc_auc': round(float(auc), 4), 'gini': round(float(2 * auc - 1), 4),
                'ks': round(float(np.max(tpr - fpr)), 4)}

    s_va, p_va = score(valid, X_va)
    s_te, p_te = score(test, X_te)
    s_tr, p_tr = score(train, X_tr)
    report = {
        'methode': 'Grille de score : classes sur apprentissage, WoE, IV, régression logistique (variables significatives), points',
        'echelle': {'score_base': BASE_SCORE, 'cote_base_bons_pour_1_mauvais': BASE_ODDS, 'pdo': PDO},
        'variables_retenues': selected,
        'variables_signe_incorrect_retirees': wrong_sign,
        'variables_retirees_non_significatives': removed_pvalue,
        'coefficients': {v: {'beta': round(beta[v], 3), 'p_value': round(float(model.pvalues[v]), 4)} for v in selected},
        'constante': round(alpha, 3),
        'vif_max': max(vif.values()), 'vif': vif,
        'correlation_max_entre_woe': round(float(corr), 2),
        'information_value': {v: {'iv': round(float(iv_s[v]), 3), 'pouvoir': force(iv_s[v])} for v in iv_s.index},
        'apprentissage': perf(y_tr, p_tr), 'validation': perf(valid['default'], p_va),
        'test': perf(test['default'], p_te),
        'score_test': {'min': int(s_te.min()), 'mediane': int(np.median(s_te)), 'max': int(s_te.max())},
        'statut': 'prototype pédagogique sur données historiques (1994), non utilisable pour des décisions de crédit',
    }
    grid.to_csv(root / 'reports/grille_de_score.csv', index=False)
    pd.DataFrame({'variable': iv_s.index, 'iv': iv_s.round(3).values,
                  'pouvoir': [force(v) for v in iv_s.values]}).to_csv(root / 'reports/information_value.csv', index=False)
    pd.DataFrame({'default': test['default'].to_numpy(), 'score': s_te.round(1), 'proba_mauvais': p_te.round(4)}) \
        .to_csv(root / 'reports/scores_test.csv', index=False)
    pd.DataFrame({'default': train['default'].to_numpy(), 'score': s_tr.round(1), 'proba_mauvais': p_tr.round(4)}) \
        .to_csv(root / 'reports/scores_apprentissage.csv', index=False)
    pd.DataFrame({'default': valid['default'].to_numpy(), 'score': s_va.round(1), 'proba_mauvais': p_va.round(4)}) \
        .to_csv(root / 'reports/scores_validation.csv', index=False)
    (root / 'reports/scorecard_metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report, grid


if __name__ == '__main__':
    rep, g = run()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print(g.to_string(index=False))
