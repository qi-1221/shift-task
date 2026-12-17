# Pendulum SAC without angular velocity

Team SHIFT onboarding task ([brief](docs/task.md)). SAC from Stable-Baselines3 is trained on
Gymnasium `Pendulum-v1` with SB3's default hyperparameters. The angular velocity θ̇ is then removed
from the observation, and performance is recovered by changing only what the agent observes.

## Setup and run

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/). It installs Python 3.12 if
you don't have it.

```sh
uv sync --locked      # exact versions from uv.lock
uv run shift-task     # train → evaluate → table → plot
```

- `uv run shift-task --smoke` runs the same pipeline at 2,000 steps per run, writing only to
  `results/smoke/` and `models/smoke/` (both gitignored). Use it to check the setup.
- `uv run pytest` runs the tests. They include a 2,000-step smoke training run per variant.

Pinned versions: Python 3.12, Gymnasium 1.x, Stable-Baselines3 2.x, all locked in `uv.lock`.
Every run uses `device="cpu"`.

## What it does

| Variant | Observation |
|---|---|
| `full` | `[cos θ, sin θ, θ̇]`, unchanged |
| `no_vel` | `[cos θ, sin θ]`, θ̇ removed |
| `stack` | the last 2 `no_vel` observations (`FrameStackObservation`). Pendulum sets θ_t = θ_{t−1} + θ̇_t·dt, so two frames recover θ̇ exactly. |

- **Training** (`src/shift_task/train.py`): SAC with SB3 defaults, seeds 0, 1, 2, 50,000 steps per
  run; 9 runs, trained one after another. SB3's `Monitor` records each training episode's return.
- **Evaluation** (`src/shift_task/evaluate.py`): 20 held-out episodes per model, reset seeds
  1000–1019, deterministic actions, in our own loop so each episode is seeded. The random
  policy plays the same 20 episodes, with its action space seeded per episode.
- **Report** (`src/shift_task/report.py`): the results table and the learning-curve plot. The plot
  shows, per variant, the mean over seeds of a trailing 10-episode (2,000-step) moving average of
  training returns, with a min–max band over seeds.

## Outputs

| Path | Contents |
|---|---|
| `results/eval_table.md`, `results/eval_table.csv` | mean ± std of evaluation return per seed, plus random policy |
| `results/learning_curves.png` | training episode return against training steps |
| `results/eval/*.json` | all 20 evaluation returns per model, with mean and std |
| `results/monitor/*.monitor.csv` | SB3 Monitor log per run (return, length, time per episode) |
| `results/timings/` | wall-clock time per run and per pipeline stage |
| `models/` | saved agents (gitignored; re-create them with `uv run shift-task`) |

## Time per stage

_TODO: fill in from `results/timings/stages.json` after the full run (step 5)._

## Time spent and next steps

_TODO (owner): roughly how many hours this took, and what I'd do with one more day._

## Repository

- `src/shift_task/`: all code; `tests/`: pytest tests
- `CLAUDE.md`: instructions for coding agents; `PLAN.md`: hand-in steps and their checks
- `docs/agents-log.md`: agent log
