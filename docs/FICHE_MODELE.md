# Fiche de validation du modèle de score

*Document généré automatiquement à partir des résultats (`scripts/generer_documentation.py`).*

## 1. Objet et statut

Grille de score de crédit pour des particuliers, avec classes de risque et perte attendue. **Prototype pédagogique** construit sur le jeu public German Credit (1994, 1 000 dossiers) : il ne doit pas servir à accorder ou refuser un crédit.

## 2. Données et découpage

- 1 000 dossiers, 30 % de mauvais payeurs (proportion fixée par construction du jeu, bien supérieure à un portefeuille réel).
- Découpage stratifié 60 / 20 / 20 (apprentissage / validation / test), graine 42, identique au modèle de machine learning du projet.
- Variables sensibles exclues par précaution : âge, statut personnel et sexe, travailleur étranger.
- Toutes les décisions sont prises sur l'apprentissage ou la validation ; le test sert uniquement au contrôle final.

## 3. Construction de la grille

1. Découpage de chaque variable en classes sur l'apprentissage (quintiles pour les variables numériques, regroupement des catégories de moins de 5 %).
2. Weight of Evidence (WoE) de chaque classe et Information Value (IV) de chaque variable.
3. Variables gardées si IV ≥ 0,02, puis élimination descendante des coefficients non significatifs (p > 0,05).
4. Régression logistique sur les WoE ; contrôle du signe des coefficients, des VIF et des corrélations.
5. Conversion en points : 600 points pour une cote de 50 bons pour 1 mauvais, +20 points quand la cote double.

| Variable | IV | Pouvoir | Retenue |
|---|---:|---|---|
| compte courant | 0,532 | fort | oui |
| historique de crédit | 0,257 | moyen | oui |
| épargne | 0,245 | moyen | oui |
| ancienneté dans l'emploi | 0,159 | moyen | oui |
| durée du crédit | 0,139 | moyen | oui |
| autres crédits en cours | 0,131 | moyen | oui |
| logement | 0,117 | moyen | oui |
| objet du crédit | 0,104 | moyen | oui |
| patrimoine | 0,093 | faible | non |
| montant du crédit | 0,037 | faible | non |
| mensualité / revenu | 0,030 | faible | oui |
| téléphone | 0,019 | inutile | non |
| type d'emploi | 0,019 | inutile | non |
| nombre de crédits | 0,001 | inutile | non |
| ancienneté dans le logement | 0,001 | inutile | non |
| personnes à charge | 0,000 | inutile | non |
| co-emprunteur ou garant | 0,000 | inutile | non |

Retirées car non significatives : patrimoine (p = 0,697), montant du crédit (p = 0,179). Signes incorrects : aucun. VIF maximal : 1,12 ; corrélation maximale entre WoE : 0,23.

## 4. Pouvoir discriminant

| Échantillon | Gini | KS |
|---|---:|---:|
| Apprentissage | 0,622 | 0,486 |
| Validation | 0,582 | 0,488 |
| Test | **0,520** | 0,455 |

Intervalle bootstrap à 95 % du Gini sur le test (2 000 tirages stratifiés) : [0,371 ; 0,660]. La baisse entre apprentissage et test reste dans cet intervalle ; avec 200 dossiers de test, le Gini est mesuré avec une incertitude importante.

## 5. Classes de risque et calibration

5 classes par quintiles du score d'apprentissage (5 et non 7, pour garder assez de défauts par classe). La PD de chaque classe est le taux de défaut observé en apprentissage.

| Classe | Score | PD (IC 95 %) | Validation : défauts / n | Test : défauts / n | Test : p-value binomiale |
|---|---|---|---:|---:|---:|
| A | ≥ 559,1 | 5,0 % (2,3 % à 10,4 %) | 2 / 40 | 4 / 38 | 0,118 |
| B | 532,3 à 559,1 | 9,2 % (5,2 % à 15,7 %) | 5 / 38 | 7 / 42 | 0,103 |
| C | 508,0 à 532,3 | 26,1 % (19,0 % à 34,6 %) | 11 / 39 | 9 / 42 | 0,599 |
| D | 483,9 à 508,0 | 46,7 % (38,0 % à 55,6 %) | 13 / 39 | 14 / 37 | 0,325 |
| E | < 483,9 | 63,3 % (54,4 % à 71,4 %) | 29 / 44 | 26 / 41 | 1,000 |

- Ordre des classes : respecté sur les trois échantillons (taux de défaut croissant de A à E).
- Calibration globale sur le test : 59,9 défauts attendus pour 60 observés ; aucune classe rejetée par le test binomial à 5 %.
- Stabilité (PSI de la répartition par classe) : 0,003 en validation, 0,003 sur le test (stable si < 0,10). Faute de dates dans les données, la stabilité est mesurée entre échantillons et non dans le temps.

## 6. Perte attendue et politique d'octroi

Hypothèses : EAD = montant du crédit, sans amortissement ; LGD = 45 % (valeur réglementaire de Bâle, approche notations internes fondation, créance senior sans garantie) ; PD = PD de la classe. Le jeu de données ne contient ni pertes ni encours : ces valeurs sont des hypothèses, pas des mesures.

| Classe | Dossiers (test) | EAD (DM) | EL (DM) | EL / EAD |
|---|---:|---:|---:|---:|
| A | 38 | 91 775 | 2 065 | 2,2 % |
| B | 42 | 146 054 | 6 047 | 4,1 % |
| C | 42 | 142 987 | 16 794 | 11,7 % |
| D | 37 | 145 577 | 30 593 | 21,0 % |
| E | 41 | 181 283 | 51 638 | 28,5 % |
| **Total** | 200 | 707 676 | 107 137 | 15,1 % |

- Sensibilité à la LGD : EL de 83 329 DM (35 %), 107 137 DM (45 %), 130 945 DM (55 %).
- Stress sur la PD : 107 137 DM (central), 160 705 DM (PD × 1,5), 192 574 DM (PD × 2, PD plafonnée à 100 %).
- **Point d'attention :** perte observée sur le test (même LGD) = 132 784 DM, soit 1,24 fois l'EL prévue (IC bootstrap 95 % : 0,98 à 1,49). La PD est calibrée sur le nombre de défauts ; or les mauvais payeurs ont en moyenne des crédits plus élevés. L'écart n'est pas significatif à 5 %, mais une banque calibrerait aussi la perte sur les montants.

Politique d'octroi choisie sur la validation (coût : mauvais payeur accepté = 5, bon payeur refusé = 1) : **accepter A à B**.

| Politique | Validation : acceptation | Validation : défaut des acceptés | Test : acceptation | Test : défaut des acceptés |
|---|---:|---:|---:|---:|
| accepter A | 20,0 % | 5,0 % | 19,0 % | 10,5 % |
| accepter A à B | 39,0 % | 9,0 % | 40,0 % | 13,8 % |
| accepter A à C | 58,5 % | 15,4 % | 61,0 % | 16,4 % |
| accepter A à D | 78,0 % | 19,9 % | 79,5 % | 21,4 % |
| accepter A à E | 100,0 % | 30,0 % | 100,0 % | 30,0 % |

## 7. Limites et points d'attention

1. Données de 1994, 1 000 dossiers, non représentatives d'un portefeuille actuel ; 30 % de mauvais payeurs par construction : les PD devraient être recalibrées sur le taux de défaut réel d'une banque.
2. Biais de sélection visible : les dossiers « compte critique ou crédits ailleurs » ont moins de défauts que « crédits de cette banque tous remboursés ». La banque n'accordait sans doute un crédit aux profils fragiles que s'ils étaient solides par ailleurs ; le modèle reproduit cette sélection et ne doit pas être lu comme une relation causale.
3. Pas de dates : ni validation temporelle ni suivi de stabilité dans le temps.
4. LGD et EAD supposées ; la perte attendue est une illustration de méthode.
5. L'exclusion des variables sensibles n'est pas une preuve d'équité (effets indirects possibles).

## 8. Reproduire

```bash
python scripts/download_data.py
python -m src.scorecard
python -m src.notation
python -m src.perte_attendue
python scripts/graphique_classes.py
python scripts/generer_documentation.py
python -m pytest -q
```
