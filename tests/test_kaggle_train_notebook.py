"""
tests/test_kaggle_train_notebook.py
Verifies 07_kaggle_dentex_train_augmented_long.ipynb: structure, syntax, and a headless Run all on CPU that
uses the real Output of notebook 06 (the zip) as its Kaggle input, trains both models with tiny settings
(larger DiffusionNet head, cosine LR, auto-epochs), and evaluates best.pth with the settings restored from
the checkpoint.
"""

import ast
import json
import shutil
import sys
from pathlib import Path

import nbformat
import pytest
from nbconvert.preprocessors import ExecutePreprocessor

NB06 = Path("notebooks/06_kaggle_dentex_augment_dataset_export.ipynb")
NB07 = Path("notebooks/07_kaggle_dentex_train_augmented_long.ipynb")


def test_notebook_structure_and_syntax():
    nb = json.loads(NB07.read_text(encoding="utf-8"))
    assert nb["metadata"]["kaggle"]["accelerator"] == "nvidiaTeslaT4"
    for idx, cell in enumerate(nb["cells"]):
        assert cell.get("source"), f"Cell {idx} is empty"
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    src = NB07.read_text(encoding="utf-8")
    for flag in ["--auto-epochs", "--lr-schedule", "--num-proposals", "--time-limit-min", "CUDA_VISIBLE_DEVICES"]:
        assert flag in src, flag
    assert "run_offline" not in src and "build_tooth_bank" not in src  # no augmentation here


def _set_config(nb, overrides):
    cfg_cell = next(c for c in nb.cells if c.cell_type == "code" and "DATA_ROOT =" in c.source)
    lines = cfg_cell.source.splitlines()
    out, skip_block = [], False
    for line in lines:
        if skip_block:
            if line.startswith("}"):
                skip_block = False
            continue
        key = next((k for k in overrides if line.startswith(k)), None)
        if key:
            out.append(overrides[key])
            skip_block = line.rstrip().endswith("{")  # replace a multi-line dict literal
        else:
            out.append(line)
    cfg_cell.source = "\n".join(out)


def test_headless_train_on_exported_dataset(tmp_path):
    sys.path.insert(0, str(Path("tests/augment").resolve()))
    from test_real_swap_pipeline import _make_dentex_dataset

    repo = tmp_path / "repo"
    for d in ["dentex_bench", "scripts", "configs"]:
        shutil.copytree(d, repo / d, ignore=shutil.ignore_patterns("__pycache__"))

    # 1. Notebook 06 makes the dataset (zip) exactly as on Kaggle
    raw_input = tmp_path / "raw_input"
    _make_dentex_dataset(raw_input / "dentex" / "quadrant-enumeration-disease", n_images=10)
    export_out = tmp_path / "export_working"
    nb6 = nbformat.read(NB06, as_version=4)
    _set_config(nb6, {"DATA_ROOT =": f"DATA_ROOT = r'{raw_input}'", "OUTPUT_ROOT =": f"OUTPUT_ROOT = r'{export_out}'",
                      "QC_PAIRS =": "QC_PAIRS = 2"})
    ExecutePreprocessor(timeout=1200, kernel_name="python3").preprocess(nb6, {"metadata": {"path": str(repo)}})
    kaggle_input = tmp_path / "input"
    shutil.copytree(export_out, kaggle_input / "dentex-augmented")
    assert (kaggle_input / "dentex-augmented" / "dentex_v2_augmented.zip").is_file()

    # 2. Notebook 07 trains both models with tiny settings
    work = tmp_path / "working"
    nb7 = nbformat.read(NB07, as_version=4)
    _set_config(nb7, {
        "DATA_ROOT =": f"DATA_ROOT = r'{kaggle_input}'",
        "OUTPUT_ROOT =": f"OUTPUT_ROOT = r'{work}'",
        "WORK_DIR =": f"WORK_DIR = r'{tmp_path / 'work'}'",
        "RUNS =": ("RUNS = {'hierarchical_net': dict(epochs=2, img_size=256, max_size=512, batch_size=2, grad_accum=1, lr=1e-4),\n"
                   "        'diffusion_net': dict(epochs=2, img_size=256, max_size=512, batch_size=2, grad_accum=1, lr=1e-4,\n"
                   "                              num_proposals=20, num_stages=2)}"),
        "MONITOR_EVERY_MIN =": "MONITOR_EVERY_MIN = 0",
        "POLL_SECONDS =": "POLL_SECONDS = 1",
    })
    ExecutePreprocessor(timeout=2400, kernel_name="python3").preprocess(nb7, {"metadata": {"path": str(repo)}})

    out = work / "v2_long_train"
    status = json.loads((out / "train_status.json").read_text(encoding="utf-8"))
    assert set(status) == {"hierarchical_net", "diffusion_net"}
    assert all(v.startswith("done") for v in status.values()), status
    for model in ["hierarchical_net", "diffusion_net"]:
        hist = json.loads((out / "checkpoints" / "augmented" / model / "history.json").read_text())
        assert [h["epoch"] for h in hist] == [1, 2]
        assert hist[0]["lr"] == pytest.approx(1e-4) and hist[1]["lr"] == pytest.approx(5e-6)  # cosine reached its end
        assert all(h["planned_epochs"] == 2 for h in hist)
    table = (out / "results_table.csv").read_text().strip().splitlines()
    assert len(table) == 3 and "nb05_mAP50" in table[0]
    eval_log = (out / "logs" / "eval_diffusion_net.log").read_text(encoding="utf-8")
    assert "'diffusion_num_proposals': 20" in eval_log and "'diffusion_num_stages': 2" in eval_log
    assert (work / "results_small.zip").is_file() and (out / "training_curves.png").is_file()
