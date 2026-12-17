"""Results table (CSV + Markdown) and the learning-curve plot (PNG)."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from shift_task.wrappers import VARIANTS  # noqa: E402

# Trailing moving average over this many training episodes (Pendulum: 200 steps each).
SMOOTH_EPISODES = 10

# Validated categorical slots 1-3 (blue, orange, aqua) on a white surface.
COLORS = {"full": "#257de0", "no_vel": "#f47230", "stack": "#00b894"}
TEXT, TEXT_2 = "#191919", "#666666"


def _eval_rows(results_dir: Path) -> list[dict]:
    """Eval summaries ordered full, no_vel, stack (by seed), then random."""
    rows = []
    for variant in VARIANTS:
        for path in sorted((results_dir / "eval").glob(f"{variant}_seed*.json")):
            rows.append(json.loads(path.read_text()))
    rows.append(json.loads((results_dir / "eval" / "random.json").read_text()))
    return rows


def make_table(results_dir: Path) -> None:
    """Write eval_table.csv and eval_table.md: mean ± std of episode return per seed."""
    rows = _eval_rows(results_dir)
    with open(results_dir / "eval_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "seed", "mean", "std", "episodes"])
        for r in rows:
            w.writerow([r["variant"], r.get("seed", ""), r["mean"], r["std"], len(r["returns"])])

    lo, hi = rows[0]["reset_seeds"]
    lines = [
        "| Policy | Seed | Return (mean ± std) |",
        "|---|---|---|",
        *(
            f"| {r['variant']} | {r.get('seed', '–')} | {r['mean']:.1f} ± {r['std']:.1f} |"
            for r in rows
        ),
        "",
        f"{len(rows[0]['returns'])} episodes per row, reset seeds {lo}–{hi}; SAC policies use "
        "deterministic actions, random samples the action space seeded per episode. "
        "std is the population std (ddof=0).",
    ]
    (results_dir / "eval_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def smooth(returns: np.ndarray, window: int = SMOOTH_EPISODES) -> np.ndarray:
    """Trailing mean over the last `window` values (fewer at the start)."""
    c = np.cumsum(np.insert(returns, 0, 0.0))
    n = np.arange(1, len(returns) + 1)
    k = np.minimum(n, window)
    return (c[n] - c[n - k]) / k


def _monitor(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(step at episode end, episode return) from an SB3 Monitor CSV."""
    with open(path) as f:
        f.readline()  # JSON header
        rows = list(csv.DictReader(f))
    steps = np.cumsum([int(r["l"]) for r in rows])
    return steps, np.array([float(r["r"]) for r in rows])


def make_plot(results_dir: Path) -> None:
    """Write learning_curves.png: smoothed training return per variant, mean and min–max over seeds."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    n_seeds = set()
    for variant in VARIANTS:
        runs = [_monitor(p) for p in sorted((results_dir / "monitor").glob(f"{variant}_seed*.monitor.csv"))]
        if not runs:
            continue
        n_seeds.add(len(runs))
        n = min(len(r[1]) for r in runs)
        steps = runs[0][0][:n]
        assert all(np.array_equal(r[0][:n], steps) for r in runs), "episode ends differ across seeds"
        curves = np.stack([smooth(r[1][:n]) for r in runs])
        color = COLORS[variant]
        ax.fill_between(steps, curves.min(0), curves.max(0), color=color, alpha=0.18, linewidth=0)
        ax.plot(steps, curves.mean(0), color=color, linewidth=2, label=variant)

    ax.set_xlabel("Training steps", color=TEXT)
    ax.set_ylabel("Episode return", color=TEXT)
    ax.set_title("SAC on Pendulum-v1: training episode return", color=TEXT, loc="left")
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_2)
    ax.margins(x=0.02)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), labelcolor=TEXT)
    seeds = "/".join(str(s) for s in sorted(n_seeds))
    fig.text(
        0.01, 0.01,
        f"Line: mean over {seeds} seeds of a trailing {SMOOTH_EPISODES}-episode "
        f"({SMOOTH_EPISODES * 200:,}-step) moving average of Monitor returns. "
        "Band: min–max over seeds.",
        color=TEXT_2, fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(results_dir / "learning_curves.png")
    plt.close(fig)
