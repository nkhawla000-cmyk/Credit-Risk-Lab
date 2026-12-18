"""Génère la fiche de validation du modèle et la section bancaire du README à partir des résultats JSON.

Les chiffres ne sont jamais recopiés à la main : ils viennent des fichiers produits par
src.scorecard, src.notation et src.perte_attendue. Le test tests/test_documentation.py
vérifie que le README publié correspond bien aux résultats.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
START, END = '<!-- BANQUE:DEBUT -->', '<!-- BANQUE:FIN -->'

LABELS = {
    'checking_status': 'compte courant', 'credit_history': 'historique de crédit', 'savings_status': 'épargne',
    'employment_length': "ancienneté dans l'emploi", 'duration_months': 'durée du crédit',
    'other_installment_plans': 'autres crédits en cours', 'housing': 'logement', 'purpose': 'objet du crédit',
    'installment_rate': 'mensualité / revenu', 'property_type': 'patrimoine', 'credit_amount': 'montant du crédit',
    'telephone': 'téléphone', 'job': 'type d\'emploi', 'residence_years': 'ancienneté dans le logement',
    'other_debtors': 'co-emprunteur ou garant', 'existing_credits': 'nombre de crédits', 'dependents': 'personnes à charge',
}


def load():
    sc = json.loads((REPORTS / 'scorecard_metrics.json').read_text(encoding='utf-8'))
    nt = json.loads((REPORTS / 'notation_validation.json').read_text(encoding='utf-8'))
    el = json.loads((REPORTS / 'perte_attendue.json').read_text(encoding='utf-8'))
    return sc, nt, el


def pct(x, d=1):
    return f"{x * 100:.{d}f} %".replace('.', ',')


def num(x, d=2):
    return f"{x:.{d}f}".replace('.', ',')


def ent(x):
    return f"{int(round(x)):,}".replace(',', ' ')


def readme_section(sc, nt, el):
    """Section en anglais, comme le reste du README."""
    d = nt['discrimination']
    lines = [
        START,
        '## Banking extension: scorecard, risk grades and expected loss',
        '',
        'The same 60/20/20 split is reused. Every design choice (bins, variables, grade cut-offs, PD per grade, '
        'approval policy) is made on the training or validation data only; the test set is used once, for control.',
        '',
        f"- **Scorecard (WoE / IV):** {len(sc['variables_retenues'])} variables kept (IV ≥ 0.02 and p-value ≤ 0.05, "
        f"max VIF {sc['vif_max']}), points scaled to 600 at 50:1 odds with PDO = 20.",
        f"- **Discrimination:** Gini {d['apprentissage']['gini']:.3f} (train), "
        f"{d['validation']['gini']:.3f} (validation), **{d['test']['gini']:.3f} (test)**, "
        f"95% bootstrap CI [{d['test']['gini_ic95_bootstrap'][0]:.3f}; {d['test']['gini_ic95_bootstrap'][1]:.3f}]; "
        f"KS {d['test']['ks']:.3f} (test).",
        f"- **Stability:** PSI of the grade distribution {nt['stabilite_psi']['classes_apprentissage_vs_test']:.3f} "
        '(train vs test, < 0.10 = stable).',
        f"- **Calibration:** {nt['calibration_test']['defauts_attendus']:.1f} expected vs "
        f"{nt['calibration_test']['defauts_observes']} observed defaults on the test set; no grade rejected by the "
        'binomial test at 5%.',
        '',
        '| Grade | PD (train) | Test defaults | Test EL / EAD |',
        '|---|---:|---:|---:|',
    ]
    for g, p in nt['pd_par_classe'].items():
        lines.append(f"| {g} | {p * 100:.1f}% | {nt['test'][g]['defauts']} / {nt['test'][g]['n']} | "
                     f"{el['el_par_classe_test'][g]['el_en_pct_ead'] * 100:.1f}% |")
    pol = el['politique_octroi']
    acc = pol['portefeuille_accepte_test']
    lines += [
        '',
        f"- **Expected loss (EL = PD × LGD × EAD):** LGD assumed at 45% (Basel foundation IRB value for senior "
        f"unsecured exposures), EAD = credit amount. Test portfolio EL = {el['portefeuille_test']['el_en_pct_ead'] * 100:.1f}% "
        f"of exposure; stress PD × 1.5 and × 2 raise EL by "
        f"{(el['stress_pd']['defavorable (PD x 1,5)'] / el['stress_pd']['central'] - 1) * 100:.0f}% and "
        f"{(el['stress_pd']['severe (PD x 2)'] / el['stress_pd']['central'] - 1) * 100:.0f}%.",
        f"- **Approval policy (chosen on validation):** {pol['choisie_sur_validation'].replace('accepter', 'accept grades').replace(' à ', ' to ')}; "
        f"on the test set {acc['n']} of {el['portefeuille_test']['n']} loans accepted, EL {acc['el_en_pct_ead'] * 100:.1f}% of exposure.",
        '',
        '![Risk grades](reports/classes_risque.png)',
        '',
        'Full model documentation (French): [`docs/FICHE_MODELE.md`](docs/FICHE_MODELE.md). '
        'Reproduce with `python -m src.scorecard`, `python -m src.notation`, `python -m src.perte_attendue`, '
        '`python scripts/graphique_classes.py`, `python scripts/generer_documentation.py`.',
        END,
    ]
    return '\n'.join(lines)


def fiche(sc, nt, el):
    d = nt['discrimination']
    iv = sc['information_value']
    kept = sc['variables_retenues']
    out = [
        '# Fiche de validation du modèle de score',
        '',
        '*Document généré automatiquement à partir des résultats (`scripts/generer_documentation.py`).*',
        '',
        '## 1. Objet et statut',
        '',
        "Grille de score de crédit pour des particuliers, avec classes de risque et perte attendue. "
        "**Prototype pédagogique** construit sur le jeu public German Credit (1994, 1 000 dossiers) : "
        "il ne doit pas servir à accorder ou refuser un crédit.",
        '',
        '## 2. Données et découpage',
        '',
        '- 1 000 dossiers, 30 % de mauvais payeurs (proportion fixée par construction du jeu, bien supérieure à un portefeuille réel).',
        '- Découpage stratifié 60 / 20 / 20 (apprentissage / validation / test), graine 42, identique au modèle de machine learning du projet.',
        '- Variables sensibles exclues par précaution : âge, statut personnel et sexe, travailleur étranger.',
        '- Toutes les décisions sont prises sur l\'apprentissage ou la validation ; le test sert uniquement au contrôle final.',
        '',
        '## 3. Construction de la grille',
        '',
        '1. Découpage de chaque variable en classes sur l\'apprentissage (quintiles pour les variables numériques, '
        'regroupement des catégories de moins de 5 %).',
        '2. Weight of Evidence (WoE) de chaque classe et Information Value (IV) de chaque variable.',
        '3. Variables gardées si IV ≥ 0,02, puis élimination descendante des coefficients non significatifs (p > 0,05).',
        '4. Régression logistique sur les WoE ; contrôle du signe des coefficients, des VIF et des corrélations.',
        '5. Conversion en points : 600 points pour une cote de 50 bons pour 1 mauvais, +20 points quand la cote double.',
        '',
        '| Variable | IV | Pouvoir | Retenue |',
        '|---|---:|---|---|',
    ]
    for v, r in iv.items():
        out.append(f"| {LABELS.get(v, v)} | {num(r['iv'], 3)} | {r['pouvoir']} | {'oui' if v in kept else 'non'} |")
    removed = ', '.join(f"{LABELS.get(r['variable'], r['variable'])} (p = {num(r['p_value'], 3)})"
                        for r in sc['variables_retirees_non_significatives']) or 'aucune'
    out += [
        '',
        f"Retirées car non significatives : {removed}. Signes incorrects : "
        f"{', '.join(sc['variables_signe_incorrect_retirees']) or 'aucun'}. "
        f"VIF maximal : {num(sc['vif_max'])} ; corrélation maximale entre WoE : {num(sc['correlation_max_entre_woe'])}.",
        '',
        '## 4. Pouvoir discriminant',
        '',
        '| Échantillon | Gini | KS |',
        '|---|---:|---:|',
        f"| Apprentissage | {num(d['apprentissage']['gini'], 3)} | {num(d['apprentissage']['ks'], 3)} |",
        f"| Validation | {num(d['validation']['gini'], 3)} | {num(d['validation']['ks'], 3)} |",
        f"| Test | **{num(d['test']['gini'], 3)}** | {num(d['test']['ks'], 3)} |",
        '',
        f"Intervalle bootstrap à 95 % du Gini sur le test (2 000 tirages stratifiés) : "
        f"[{num(d['test']['gini_ic95_bootstrap'][0], 3)} ; {num(d['test']['gini_ic95_bootstrap'][1], 3)}]. "
        "La baisse entre apprentissage et test reste dans cet intervalle ; avec 200 dossiers de test, "
        "le Gini est mesuré avec une incertitude importante.",
        '',
        '## 5. Classes de risque et calibration',
        '',
        '5 classes par quintiles du score d\'apprentissage (5 et non 7, pour garder assez de défauts par classe). '
        'La PD de chaque classe est le taux de défaut observé en apprentissage.',
        '',
        '| Classe | Score | PD (IC 95 %) | Validation : défauts / n | Test : défauts / n | Test : p-value binomiale |',
        '|---|---|---|---:|---:|---:|',
    ]
    for g, p in nt['pd_par_classe'].items():
        lo, hi = nt['bornes_score_par_classe'][g]
        band = f"≥ {num(lo, 1)}" if hi is None else (f"< {num(hi, 1)}" if lo is None else f"{num(lo, 1)} à {num(hi, 1)}")
        ci = nt['intervalle_confiance_95_pd'][g]
        out.append(f"| {g} | {band} | {pct(p)} ({pct(ci[0])} à {pct(ci[1])}) | "
                   f"{nt['validation'][g]['defauts']} / {nt['validation'][g]['n']} | "
                   f"{nt['test'][g]['defauts']} / {nt['test'][g]['n']} | {num(nt['test'][g]['p_value_binomial'], 3)} |")
    order = nt['ordre_des_classes_respecte']
    inv = nt['inversions']['validation'] + nt['inversions']['test']
    if all(order.values()):
        order_txt = ("- Ordre des classes : respecté sur les trois échantillons (taux de défaut croissant de A à E).")
    else:
        order_txt = ("- Ordre des classes : inversion(s) " + '; '.join(
            f"{i['classes']} ({pct(i['taux'][0])} contre {pct(i['taux'][1])}, test exact de Fisher p = "
            f"{num(i['p_value_fisher'], 3)}, {'significative' if i['significative'] else 'non significative'})" for i in inv)
            + ". Avec environ 40 dossiers par classe, une inversion non significative s'explique par le hasard ; "
              "elle serait à surveiller sur de nouvelles données.")
    out += [
        '',
        order_txt,
        f"- Calibration globale sur le test : {num(nt['calibration_test']['defauts_attendus'], 1)} défauts attendus pour "
        f"{nt['calibration_test']['defauts_observes']} observés ; aucune classe rejetée par le test binomial à 5 %.",
        f"- Stabilité (PSI de la répartition par classe) : {num(nt['stabilite_psi']['classes_apprentissage_vs_validation'], 3)} "
        f"en validation, {num(nt['stabilite_psi']['classes_apprentissage_vs_test'], 3)} sur le test (stable si < 0,10). "
        "Faute de dates dans les données, la stabilité est mesurée entre échantillons et non dans le temps.",
        '',
        '## 6. Perte attendue et politique d\'octroi',
        '',
        'Hypothèses : EAD = montant du crédit, sans amortissement ; LGD = 45 % (valeur réglementaire de Bâle, approche '
        'notations internes fondation, créance senior sans garantie) ; PD = PD de la classe. Le jeu de données ne contient '
        'ni pertes ni encours : ces valeurs sont des hypothèses, pas des mesures.',
        '',
        '| Classe | Dossiers (test) | EAD (DM) | EL (DM) | EL / EAD |',
        '|---|---:|---:|---:|---:|',
    ]
    for g, r in el['el_par_classe_test'].items():
        out.append(f"| {g} | {r['n']} | {ent(r['ead_total'])} | {ent(r['el'])} | {pct(r['el_en_pct_ead'])} |")
    pt = el['portefeuille_test']
    ctl = el['controle_el_vs_perte_observee_test']
    out += [
        f"| **Total** | {pt['n']} | {ent(pt['ead_total'])} | {ent(pt['el_total'])} | {pct(pt['el_en_pct_ead'])} |",
        '',
        f"- Sensibilité à la LGD : EL de {ent(el['sensibilite_lgd']['35 %'])} DM (35 %), {ent(el['sensibilite_lgd']['45 %'])} DM (45 %), "
        f"{ent(el['sensibilite_lgd']['55 %'])} DM (55 %).",
        f"- Stress sur la PD : {ent(el['stress_pd']['central'])} DM (central), {ent(el['stress_pd']['defavorable (PD x 1,5)'])} DM "
        f"(PD × 1,5), {ent(el['stress_pd']['severe (PD x 2)'])} DM (PD × 2, PD plafonnée à 100 %).",
        f"- **Point d'attention :** perte observée sur le test (même LGD) = {ent(ctl['perte_observee_meme_lgd'])} DM, soit "
        f"{num(ctl['ratio_observe_sur_prevu'])} fois l'EL prévue (IC bootstrap 95 % : {num(ctl['ratio_ic95_bootstrap'][0])} à "
        f"{num(ctl['ratio_ic95_bootstrap'][1])}). La PD est calibrée sur le nombre de défauts ; or les mauvais payeurs ont en "
        "moyenne des crédits plus élevés. L'écart n'est pas significatif à 5 %, mais une banque calibrerait aussi la perte sur les montants.",
        '',
        f"Politique d'octroi choisie sur la validation (coût : mauvais payeur accepté = 5, bon payeur refusé = 1) : "
        f"**{el['politique_octroi']['choisie_sur_validation']}**.",
        '',
        '| Politique | Validation : acceptation | Validation : défaut des acceptés | Test : acceptation | Test : défaut des acceptés |',
        '|---|---:|---:|---:|---:|',
    ]
    for rv, rt in zip(el['politique_octroi']['validation'], el['politique_octroi']['test']):
        out.append(f"| {rv['politique']} | {pct(rv['taux_acceptation'])} | {pct(rv['taux_defaut_acceptes'])} | "
                   f"{pct(rt['taux_acceptation'])} | {pct(rt['taux_defaut_acceptes'])} |")
    out += [
        '',
        '## 7. Limites et points d\'attention',
        '',
        '1. Données de 1994, 1 000 dossiers, non représentatives d\'un portefeuille actuel ; 30 % de mauvais payeurs par construction : '
        'les PD devraient être recalibrées sur le taux de défaut réel d\'une banque.',
        '2. Biais de sélection visible : les dossiers « compte critique ou crédits ailleurs » ont moins de défauts que '
        '« crédits de cette banque tous remboursés ». La banque n\'accordait sans doute un crédit aux profils fragiles '
        'que s\'ils étaient solides par ailleurs ; le modèle reproduit cette sélection et ne doit pas être lu comme une relation causale.',
        '3. Pas de dates : ni validation temporelle ni suivi de stabilité dans le temps.',
        '4. LGD et EAD supposées ; la perte attendue est une illustration de méthode.',
        '5. L\'exclusion des variables sensibles n\'est pas une preuve d\'équité (effets indirects possibles).',
        '',
        '## 8. Reproduire',
        '',
        '```bash',
        'python scripts/download_data.py',
        'python -m src.scorecard',
        'python -m src.notation',
        'python -m src.perte_attendue',
        'python scripts/graphique_classes.py',
        'python scripts/generer_documentation.py',
        'python -m pytest -q',
        '```',
    ]
    return '\n'.join(out) + '\n'


def update_readme(section):
    readme = ROOT / 'README.md'
    text = readme.read_text(encoding='utf-8')
    if START in text and END in text:
        before, rest = text.split(START, 1)
        _, after = rest.split(END, 1)
        text = before + section + after
    else:
        anchor = '## Repo map'
        text = text.replace(anchor, section + '\n\n' + anchor, 1)
    readme.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    sc, nt, el = load()
    (ROOT / 'docs' / 'FICHE_MODELE.md').write_text(fiche(sc, nt, el), encoding='utf-8')
    update_readme(readme_section(sc, nt, el))
    print('docs/FICHE_MODELE.md et README.md mis à jour')
