"""Graphique : PD par classe de risque (apprentissage) et taux de défaut observés (validation, test)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPORTS = Path('reports')

if __name__ == '__main__':
    r = json.loads((REPORTS / 'notation_validation.json').read_text(encoding='utf-8'))
    grades = list(r['pd_par_classe'])
    x = np.arange(len(grades))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w, [r['pd_par_classe'][g] for g in grades], w, label='PD calibrée (apprentissage)', color='#1f4e79')
    ax.bar(x, [r['validation'][g]['taux_defaut'] for g in grades], w, label='Taux observé (validation)', color='#7fa7c9')
    ax.bar(x + w, [r['test'][g]['taux_defaut'] for g in grades], w, label='Taux observé (test)', color='#c9a227')
    ax.set_xticks(x, grades)
    ax.set_xlabel('Classe de risque (A = risque le plus faible)')
    ax.set_ylabel('Taux de défaut')
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title('Classes de risque : PD calibrée et défauts observés')
    ax.legend(frameon=False, fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / 'classes_risque.png', dpi=150)
    print('reports/classes_risque.png')
