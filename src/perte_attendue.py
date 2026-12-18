"""Perte attendue (EL = PD x LGD x EAD), politique d'octroi et scénarios de stress.

Hypothèses (écrites comme telles, le jeu de données ne contient ni pertes ni encours) :
- EAD = montant du crédit accordé (en DM), sans amortissement ;
- LGD = 45 %, valeur réglementaire de Bâle (approche notations internes fondation)
  pour une créance senior sans garantie ; sensibilité à 35 % et 55 % ;
- PD = PD de la classe de risque, calibrée sur l'apprentissage (src.notation).

La politique d'octroi (classes acceptées) est choisie sur la validation avec les mêmes
coûts que src/train.py (mauvais payeur accepté = 5, bon payeur refusé = 1), puis
seulement mesurée sur le test.

Prérequis : python -m src.scorecard puis python -m src.notation.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_data
from src.notation import GRADES
from src.scorecard import split

LGD = 0.45
LGD_SENSIBILITE = [0.35, 0.45, 0.55]
STRESS = {'central': 1.0, 'defavorable (PD x 1,5)': 1.5, 'severe (PD x 2)': 2.0}
COST_MISSED_DEFAULT, COST_FALSE_ALARM = 5.0, 1.0


def attach_amounts(scores, part):
    out = scores.copy()
    out['ead'] = part['credit_amount'].to_numpy()
    return out


def expected_loss(df, pd_by_grade, lgd=LGD, pd_mult=1.0):
    pd_ = df['classe'].map(pd_by_grade).clip(upper=1.0) * pd_mult
    return (pd_.clip(upper=1.0) * lgd * df['ead'])


def policy_table(df):
    """Pour chaque politique « accepter les classes A à X » : taux d'acceptation, défauts acceptés, coût."""
    rows = []
    for k in range(1, len(GRADES) + 1):
        accepted = df['classe'].isin(GRADES[:k])
        acc = df[accepted]
        rej = df[~accepted]
        fn = int(acc['default'].sum())             # mauvais payeurs acceptés
        fp = int((rej['default'] == 0).sum())      # bons payeurs refusés
        rows.append({
            'politique': f'accepter {GRADES[0]} à {GRADES[k - 1]}' if k > 1 else 'accepter A',
            'taux_acceptation': round(float(accepted.mean()), 3),
            'taux_defaut_acceptes': round(float(acc['default'].mean()), 3) if len(acc) else None,
            'part_des_mauvais_evites': round(float(rej['default'].sum() / df['default'].sum()), 3),
            'cout_erreurs': COST_MISSED_DEFAULT * fn + COST_FALSE_ALARM * fp,
        })
    return rows


def run(data_path='data/german.data', root='.'):
    root = Path(root)
    rep = root / 'reports'
    notation = json.loads((rep / 'notation_validation.json').read_text(encoding='utf-8'))
    pd_by_grade = notation['pd_par_classe']
    _, valid, test = split(load_data(data_path))
    va = attach_amounts(pd.read_csv(rep / 'scores_validation.csv'), valid)
    te = attach_amounts(pd.read_csv(rep / 'scores_test.csv'), test)
    # Contrôle d'alignement : mêmes dossiers, même ordre que lors du calcul des scores.
    assert (va['default'].to_numpy() == valid['default'].to_numpy()).all()
    assert (te['default'].to_numpy() == test['default'].to_numpy()).all()

    te['el'] = expected_loss(te, pd_by_grade)
    by_grade = {}
    for g in GRADES:
        d = te[te['classe'] == g]
        by_grade[g] = {'n': int(len(d)), 'ead_total': round(float(d['ead'].sum())),
                       'pd': pd_by_grade[g], 'el': round(float(d['el'].sum())),
                       'el_en_pct_ead': round(float(d['el'].sum() / d['ead'].sum()), 4) if len(d) else None}
    el_total = float(te['el'].sum())
    perte_observee = float((te['default'] * LGD * te['ead']).sum())   # même hypothèse de LGD
    # Intervalle bootstrap du ratio perte observée / EL : s'il contient 1, l'écart peut venir du hasard.
    rng = np.random.default_rng(42)
    loss_i = (te['default'] * LGD * te['ead']).to_numpy()
    el_i = te['el'].to_numpy()
    ratios = []
    for _ in range(2000):
        s = rng.integers(0, len(te), len(te))
        ratios.append(loss_i[s].sum() / el_i[s].sum())
    ratio_ci = [round(float(np.percentile(ratios, 2.5)), 3), round(float(np.percentile(ratios, 97.5)), 3)]

    # Politique d'octroi : choix sur la validation, mesure sur le test
    pol_va = policy_table(va)
    best = min(pol_va, key=lambda r: r['cout_erreurs'])
    pol_te = policy_table(te)
    chosen_k = [r['politique'] for r in pol_va].index(best['politique']) + 1
    accepted_te = te['classe'].isin(GRADES[:chosen_k])

    report = {
        'hypotheses': {'ead': 'montant du crédit (DM), sans amortissement',
                       'lgd': LGD, 'pd': 'PD de la classe, calibrée sur l\'apprentissage'},
        'portefeuille_test': {'n': int(len(te)), 'ead_total': round(float(te['ead'].sum())),
                              'el_total': round(el_total), 'el_en_pct_ead': round(el_total / te['ead'].sum(), 4)},
        'el_par_classe_test': by_grade,
        'controle_el_vs_perte_observee_test': {
            'el_prevue': round(el_total), 'perte_observee_meme_lgd': round(perte_observee),
            'ratio_observe_sur_prevu': round(perte_observee / el_total, 3),
            'ratio_ic95_bootstrap': ratio_ci,
            'lecture': ("La PD est calibrée sur le nombre de défauts, pas sur les montants : les mauvais payeurs "
                        "du test ont en moyenne des crédits plus élevés, d'où une perte observée supérieure à l'EL. "
                        "Si l'intervalle contient 1, l'écart n'est pas statistiquement significatif.")},
        'sensibilite_lgd': {f'{int(l * 100)} %': round(float(expected_loss(te, pd_by_grade, lgd=l).sum())) for l in LGD_SENSIBILITE},
        'stress_pd': {k: round(float(expected_loss(te, pd_by_grade, pd_mult=m).sum())) for k, m in STRESS.items()},
        'politique_octroi': {
            'choisie_sur_validation': best['politique'],
            'validation': pol_va, 'test': pol_te,
            'portefeuille_accepte_test': {
                'n': int(accepted_te.sum()),
                'el': round(float(te.loc[accepted_te, 'el'].sum())),
                'el_en_pct_ead': round(float(te.loc[accepted_te, 'el'].sum() / te.loc[accepted_te, 'ead'].sum()), 4)}},
        'statut': 'illustration pédagogique : LGD et EAD sont des hypothèses, pas des mesures',
    }
    (rep / 'perte_attendue.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, ensure_ascii=False))
