"""Le README et la fiche du modèle doivent correspondre exactement aux résultats JSON."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
NEEDED = ['scorecard_metrics.json', 'notation_validation.json', 'perte_attendue.json']


@pytest.mark.skipif(not all((REPORTS / f).exists() for f in NEEDED),
                    reason='résultats bancaires non générés localement')
def test_readme_and_model_sheet_match_results():
    import importlib.util
    spec = importlib.util.spec_from_file_location('gen', ROOT / 'scripts' / 'generer_documentation.py')
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    sc, nt, el = gen.load()
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    assert gen.readme_section(sc, nt, el) in readme
    assert (ROOT / 'docs' / 'FICHE_MODELE.md').read_text(encoding='utf-8') == gen.fiche(sc, nt, el)
