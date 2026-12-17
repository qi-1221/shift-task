"""Table and plot from small hand-made eval JSONs and Monitor CSVs."""

import csv
import json

import numpy as np
import pytest

from shift_task.report import make_plot, make_table, smooth
from shift_task.wrappers import VARIANTS

SEEDS = (0, 1, 2)


def _write_eval(path, variant, seed=None, offset=0.0):
    returns = [-100.0 + offset, -200.0 + offset]
    d = {"variant": variant, "reset_seeds": [1000, 1019], "mean": float(np.mean(returns)),
         "std": float(np.std(returns)), "returns": returns}
    if seed is not None:
        d["seed"] = seed
    path.write_text(json.dumps(d))


@pytest.fixture
def results(tmp_path):
    (tmp_path / "eval").mkdir()
    (tmp_path / "monitor").mkdir()
    for i, v in enumerate(VARIANTS):
        for s in SEEDS:
            _write_eval(tmp_path / "eval" / f"{v}_seed{s}.json", v, s, offset=10 * i + s)
            with open(tmp_path / "monitor" / f"{v}_seed{s}.monitor.csv", "w") as f:
                f.write('#{"t_start": 0, "env_id": "Pendulum-v1"}\nr,l,t\n')
                for ep in range(15):
                    f.write(f"{-1000 + 50 * ep + s},200,{ep}\n")
    _write_eval(tmp_path / "eval" / "random.json", "random")
    return tmp_path


def test_table(results):
    make_table(results)
    with open(results / "eval_table.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["policy"], r["seed"]) for r in rows] == [
        *((v, str(s)) for v in VARIANTS for s in SEEDS), ("random", "")
    ]
    assert float(rows[1]["mean"]) == pytest.approx(-149.0)  # full seed 1
    assert float(rows[1]["std"]) == pytest.approx(50.0)
    md = (results / "eval_table.md").read_text(encoding="utf-8")
    assert "| full | 1 | -149.0 ± 50.0 |" in md
    assert "| random | – | -150.0 ± 50.0 |" in md


def test_plot_writes_png(results):
    make_plot(results)
    png = results / "learning_curves.png"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_smooth_trailing_window():
    x = np.arange(1.0, 6.0)  # 1..5
    np.testing.assert_allclose(smooth(x, window=3), [1, 1.5, 2, 3, 4])
