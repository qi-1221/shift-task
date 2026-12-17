"""Final evaluation: reproducible returns on seeds 1000–1019, for smoke models and random."""

import json

import numpy as np
import pytest

from shift_task.evaluate import EVAL_SEEDS, evaluate, evaluate_random
from shift_task.train import output_dirs, train
from shift_task.wrappers import VARIANTS

SEED = 0
RANDOM_MEAN_BRIEF = -1200  # "The random policy gets about −1,200" (docs/task.md)
RANDOM_MEAN_TOL = 250  # chosen before the first run


@pytest.fixture(scope="module", params=VARIANTS)
def smoke_variant(request):
    """A smoke model for this variant; trained (2,000 steps) only if missing."""
    _, models_dir = output_dirs(smoke=True)
    if not (models_dir / f"{request.param}_seed{SEED}.zip").is_file():
        train(request.param, SEED, smoke=True)
    return request.param


def test_model_eval_is_reproducible(smoke_variant):
    first = evaluate(smoke_variant, SEED, smoke=True)
    second = evaluate(smoke_variant, SEED, smoke=True)
    assert len(first["returns"]) == len(EVAL_SEEDS) == 20
    assert first["returns"] == second["returns"]


def test_eval_file_matches_returns(smoke_variant):
    summary = evaluate(smoke_variant, SEED, smoke=True)
    results_dir, _ = output_dirs(smoke=True)
    saved = json.loads((results_dir / "eval" / f"{smoke_variant}_seed{SEED}.json").read_text())
    assert saved == summary
    assert saved["mean"] == pytest.approx(np.mean(saved["returns"]))
    assert saved["std"] == pytest.approx(np.std(saved["returns"]))


def test_random_policy_reproducible_and_near_brief():
    first = evaluate_random(smoke=True)
    second = evaluate_random(smoke=True)
    assert first["returns"] == second["returns"]
    assert len(first["returns"]) == 20
    assert abs(first["mean"] - RANDOM_MEAN_BRIEF) < RANDOM_MEAN_TOL
