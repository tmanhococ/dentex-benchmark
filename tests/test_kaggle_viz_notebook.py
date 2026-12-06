"""Notebook 08 (visualize the tooth-swap pipeline) is generated from scripts/generate_kaggle_viz_notebook.py."""
import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _cells():
    spec = importlib.util.spec_from_file_location("gen08", ROOT / "scripts" / "generate_kaggle_viz_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_cells()


def test_code_cells_parse():
    for c in _cells():
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))


def test_committed_notebook_matches_generator():
    nb = json.loads((ROOT / "notebooks" / "08_kaggle_visualize_augment_pipeline.ipynb").read_text(encoding="utf-8"))
    assert [c["source"] for c in nb["cells"]] == [c["source"] for c in _cells()]


def test_replay_is_checked_against_execute():
    src = "".join("".join(c["source"]) for c in _cells() if c["cell_type"] == "code")
    assert "np.array_equal(final, ref)" in src and "raise AssertionError" in src
    assert "viz_pipeline.zip" in src
