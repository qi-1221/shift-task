"""Train SAC (SB3 defaults) on one Pendulum-v1 variant and seed."""

import json
import time
from pathlib import Path

from stable_baselines3 import SAC

from shift_task.wrappers import make_env

SEEDS = (0, 1, 2)
TOTAL_STEPS = 50_000
SMOKE_STEPS = 2_000


def output_dirs(smoke: bool) -> tuple[Path, Path]:
    """(results_dir, models_dir): smoke runs go to their own gitignored subfolders."""
    if smoke:
        return Path("results/smoke"), Path("models/smoke")
    return Path("results"), Path("models")


def train(variant: str, seed: int, smoke: bool = False) -> SAC:
    """Train one run; save the model, its Monitor CSV and its wall-clock time."""
    results_dir, models_dir = output_dirs(smoke)
    steps = SMOKE_STEPS if smoke else TOTAL_STEPS
    name = f"{variant}_seed{seed}"
    for d in (results_dir / "monitor", results_dir / "timings", models_dir):
        d.mkdir(parents=True, exist_ok=True)

    env = make_env(variant, monitor_file=str(results_dir / "monitor" / f"{name}.monitor.csv"))
    model = SAC("MlpPolicy", env, seed=seed, device="cpu")
    start = time.perf_counter()
    model.learn(total_timesteps=steps)
    seconds = time.perf_counter() - start
    env.close()

    model.save(models_dir / f"{name}.zip")
    timing = {"variant": variant, "seed": seed, "steps": steps, "seconds": seconds}
    (results_dir / "timings" / f"train_{name}.json").write_text(json.dumps(timing, indent=2))
    return model
