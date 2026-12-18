"""Dashboard de démonstration : pas une application de décision de crédit."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
METRICS = REPORTS / "metrics.json"
PREDICTIONS = REPORTS / "test_predictions.csv"

st.set_page_config(page_title="Credit Risk Lab | Explainable ML", layout="wide")
st.title("Credit Risk Lab | Scoring explicable")
st.warning(
    "Prototype pédagogique : German Credit (1994), petit échantillon historique. "
    "Ne pas utiliser pour des décisions d'octroi ou de refus de crédit."
)

if not METRICS.exists() or not PREDICTIONS.exists():
    st.info(
        "Résultats locaux absents. Télécharge les données via "
        "`python scripts/download_data.py` (ou manuellement), puis exécute "
        "`python -m src.train` depuis la racine du projet."
    )
    st.stop()

report = json.loads(METRICS.read_text(encoding="utf-8"))
predictions = pd.read_csv(PREDICTIONS)
test = report["test_final"]
winner = report["modele_retenu"]
threshold = float(report["seuil_retenu_sur_validation"])

st.header("Évaluation sur l'échantillon de test indépendant")
a, b, c, d = st.columns(4)
a.metric("ROC-AUC", f"{test['roc_auc']:.3f}")
b.metric("PR-AUC", f"{test['pr_auc']:.3f}")
c.metric("Score de Brier", f"{test['brier']:.3f}")
d.metric("Coût / dossier (unités)", f"{test['erreur_cout_par_dossier']:.3f}")
st.write(f"**Modèle sélectionné sur validation :** {winner}  |  "
         f"**Seuil fixé sur validation :** {threshold:.2f}")
st.caption(
    "Coûts illustratifs UCI : faux négatif = 5, faux positif = 1. "
    "Le modèle et son seuil ne sont pas réajustés avec le test."
)

left, right = st.columns(2)
with left:
    st.subheader("Distribution des probabilités prédites")
    hist = pd.cut(predictions["predicted_probability"], bins=10).value_counts(sort=False)
    hist.index = hist.index.astype(str)
    st.bar_chart(hist)
with right:
    st.subheader("Matrice de confusion (test)")
    matrix = pd.DataFrame(
        {"Prévision bon risque": [test["tn"], test["fn"]],
         "Prévision mauvais risque": [test["fp"], test["tp"]]},
        index=["Vrai bon risque", "Vrai mauvais risque"],
    )
    st.dataframe(matrix, width="stretch")

st.subheader("Comparaison sur validation (pas sur le test)")
st.dataframe(
    pd.DataFrame([
        {"modele": name, "seuil": candidate["seuil_validation"], **candidate["validation"]}
        for name, candidate in report["candidats_validation"].items()
    ]),
    width="stretch",
)

st.divider()
st.header("Explicabilité : contributions SHAP")
st.write(
    "Les valeurs SHAP décrivent les contributions aux probabilités prédites "
    "par le modèle calibré, et non les causes du risque."
)
shap_metadata_path = REPORTS / "shap_metadata.json"
if shap_metadata_path.exists():
    shap_metadata = json.loads(shap_metadata_path.read_text(encoding="utf-8"))
    n_explained = shap_metadata.get("n_explained", "inconnu")
    st.caption(f"Importance calculée sur {n_explained} dossiers de validation échantillonnés.")
else:
    st.caption(
        "Ancienne analyse illustrative sur cinq dossiers de validation. "
        "Pour une étude plus étendue : `python -m src.explication_shap`."
    )
if shap_metadata_path.exists():
    explained_model = shap_metadata.get("model_selected")
    if explained_model and explained_model != winner:
        st.warning("Les graphiques SHAP ont été générés pour un autre modèle. Recalcule-les.")

for title, filename in [
    ("Importance moyenne absolue des variables", "shap_global.png"),
    ("Explication d'un dossier de validation", "shap_individuel.png"),
]:
    path = REPORTS / filename
    st.subheader(title)
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.info("Graphique absent. Lance `python -m src.explication_shap`.")

st.divider()
st.header("Validation statistique descriptive")
advanced_path = REPORTS / "validation_avancee.json"
if advanced_path.exists():
    advanced = json.loads(advanced_path.read_text(encoding="utf-8"))
    bounds = advanced.get("roc_auc_ic95_bootstrap_stratifie")
    if bounds and len(bounds) == 2:
        st.info(
            f"ROC-AUC = {advanced['roc_auc_test']:.3f} | "
            f"IC bootstrap stratifié 95 % : [{bounds[0]:.3f} ; {bounds[1]:.3f}] "
            "(estimation sur 200 observations)."
        )
else:
    st.info("Calculs avancés absents. Lance `python -m src.validation_avancee`.")

for title, filename in [
    ("Courbe ROC", "roc_test.png"),
    ("Calibration des probabilités", "calibration_test.png"),
]:
    path = REPORTS / filename
    st.subheader(title)
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.info("Graphique absent : lance `python -m src.validation_avancee`.")

st.divider()
st.header("Version bancaire : grille de score, classes de risque et perte attendue")
sc_path, nt_path, el_path = (REPORTS / "scorecard_metrics.json", REPORTS / "notation_validation.json",
                             REPORTS / "perte_attendue.json")
if sc_path.exists() and nt_path.exists() and el_path.exists():
    sc_rep = json.loads(sc_path.read_text(encoding="utf-8"))
    nt = json.loads(nt_path.read_text(encoding="utf-8"))
    el = json.loads(el_path.read_text(encoding="utf-8"))
    a, b, c, d = st.columns(4)
    a.metric("Gini (test)", f"{nt['discrimination']['test']['gini']:.2f}")
    b.metric("KS (test)", f"{nt['discrimination']['test']['ks']:.2f}")
    c.metric("PSI classes (test)", f"{nt['stabilite_psi']['classes_apprentissage_vs_test']:.3f}")
    d.metric("Défauts prévus / observés", f"{nt['calibration_test']['defauts_attendus']:.0f} / "
             f"{nt['calibration_test']['defauts_observes']}")
    st.subheader("Classes de risque")
    rows = []
    for g, pdg in nt["pd_par_classe"].items():
        rows.append({"Classe": g, "Score": nt["bornes_score_par_classe"][g],
                     "PD calibrée": f"{pdg:.1%}",
                     "Défauts observés (test)": f"{nt['test'][g]['defauts']} / {nt['test'][g]['n']}",
                     "EL en % de l'EAD (test)": f"{el['el_par_classe_test'][g]['el_en_pct_ead']:.1%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    chart = REPORTS / "classes_risque.png"
    if chart.exists():
        st.image(str(chart), width="stretch")
    grid_path = REPORTS / "grille_de_score.csv"
    if grid_path.exists():
        st.subheader("Grille de score (points par caractéristique)")
        grid = pd.read_csv(grid_path)
        st.dataframe(grid[["variable", "libelle", "taux_mauvais", "points"]], hide_index=True,
                     width="stretch")
    pol = el["politique_octroi"]
    st.info(
        f"Politique d'octroi choisie sur la validation : **{pol['choisie_sur_validation']}**. "
        f"Perte attendue du portefeuille test : {el['portefeuille_test']['el_en_pct_ead']:.1%} de l'EAD "
        f"(LGD supposée {el['hypotheses']['lgd']:.0%}, EAD = montant du crédit)."
    )
    st.caption("LGD et EAD sont des hypothèses : le jeu de données ne contient ni pertes réelles ni encours.")
else:
    st.info("Lance `python -m src.scorecard`, `python -m src.notation` puis `python -m src.perte_attendue`.")

st.caption(
    "Limites : données anciennes et non représentatives des demandes actuelles, "
    "test réduit, risque de sélection sur validation, analyses exploratoires "
    "aussi menées sur les 1 000 observations. Aucun usage bancaire réel."
)
