"""Smoke test: a 2,000-step run per variant, written only to results/smoke/ and models/smoke/."""

import csv
import json
from pathlib import Path

import pytest

from shift_task.train import SMOKE_STEPS, output_dirs, train
from shift_task.wrappers import VARIANTS

SEED = 0
EPISODE_STEPS = 200  # Pendulum-v1 truncates every episode at 200 steps.


def _non_smoke_files() -> dict[Path, float]:
    """Every file under results/ and models/ outside smoke/, with its modification time."""
    files = {}
    for root in (Path("results"), Path("models")):
        if root.exists():
            for p in root.rglob("*"):
                if p.is_file() and "smoke" not in p.relative_to(root).parts[:1]:
                    files[p] = p.stat().st_mtime
    return files


@pytest.mark.parametrize("variant", VARIANTS)
def test_smoke_run(variant):
    before = _non_smoke_files()
    model = train(variant, SEED, smoke=True)
    assert _non_smoke_files() == before

    assert model.seed == SEED
    assert model.device.type == "cpu"

    results_dir, models_dir = output_dirs(smoke=True)
    name = f"{variant}_seed{SEED}"
    assert (models_dir / f"{name}.zip").is_file()

    # Monitor CSV: first line is a JSON header, then columns r (return), l (length), t (time).
    with open(results_dir / "monitor" / f"{name}.monitor.csv") as f:
        assert f.readline().startswith("#")
        rows = list(csv.DictReader(f))
    assert len(rows) == SMOKE_STEPS // EPISODE_STEPS
    assert sum(int(r["l"]) for r in rows) == SMOKE_STEPS
    assert all(float(r["r"]) <= 0 for r in rows)  # Pendulum rewards are never positive.

    timing = json.loads((results_dir / "timings" / f"train_{name}.json").read_text())
    assert timing["steps"] == SMOKE_STEPS
    assert timing["seconds"] > 0
