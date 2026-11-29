"""Unit tests for the per-epoch LR schedule and the auto-epochs budget fit in scripts/train.py."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("train_script", Path("scripts/train.py"))
train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train)


def test_constant_schedule_keeps_base_lr():
    assert train.lr_for_epoch(1e-4, 7, 20, "constant") == pytest.approx(1e-4)


def test_cosine_starts_at_base_and_ends_at_floor():
    assert train.lr_for_epoch(1e-4, 1, 20, "cosine", 0.05) == pytest.approx(1e-4)
    assert train.lr_for_epoch(1e-4, 20, 20, "cosine", 0.05) == pytest.approx(5e-6)
    mid = train.lr_for_epoch(1e-4, 10, 19, "cosine", 0.05)
    assert mid == pytest.approx(5e-6 + (1e-4 - 5e-6) * 0.5)


def test_cosine_is_monotone_and_first_epoch_independent_of_total():
    lrs = [train.lr_for_epoch(2e-4, e, 30, "cosine") for e in range(1, 31)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))
    # Epoch 1 has the same LR whatever the total, so --auto-epochs can shorten the plan after epoch 1
    assert train.lr_for_epoch(2e-4, 1, 30, "cosine") == train.lr_for_epoch(2e-4, 1, 12, "cosine")


def test_fit_epochs_uses_slowest_epoch_with_margin():
    # 100 min budget, 10 min used by one 10-minute epoch -> 90 min left / 11 min = 8 more epochs
    assert train.fit_epochs(started_at=0.0, limit_min=100, epochs_done=1, epoch_seconds=[600], now=600) == 9
    assert train.fit_epochs(started_at=0.0, limit_min=10, epochs_done=1, epoch_seconds=[600], now=600) == 1


def test_new_cli_flags_parse():
    args = train.parse_args(["--model", "diffusion_net", "--img-size", "1024", "--max-size", "2048",
                             "--lr-schedule", "cosine", "--num-proposals", "300", "--num-stages", "6",
                             "--auto-epochs"])
    assert (args.img_size, args.max_size, args.lr_schedule, args.num_proposals, args.num_stages, args.auto_epochs) == \
        (1024, 2048, "cosine", 300, 6, True)
