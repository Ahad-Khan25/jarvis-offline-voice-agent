import ast
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_all_python_modules_parse_cleanly():
    py_files = list((ROOT / "nlp_router").glob("*.py")) + list((ROOT / "voice_io" / "src").glob("*.py"))
    assert len(py_files) >= 10
    for fp in py_files:
        ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))


def test_intents_dataset_well_formed():
    intents_csv = ROOT / "nlp_router" / "data" / "intents.csv"
    assert intents_csv.exists()
    with intents_csv.open(encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) > 15
