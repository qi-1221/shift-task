# Pendulum SAC — Team SHIFT onboarding task

Train SAC (Stable-Baselines3) on Gymnasium Pendulum-v1, remove the angular velocity from the
observation, then recover performance by changing the observation only.
Brief (read it when scope or a report item is unclear): `docs/task.md`.
Before starting any work, read `PLAN.md`: the hand-in steps, their checks, and how we work.

## Run

- Install: `uv sync`
- Everything (train, evaluate, table, plot): `uv run shift-task`
- Tests: `uv run pytest`

All code lives in src/shift_task/. results/ holds the tables (CSV, Markdown), the plot (PNG) and
timings; models/ holds saved agents and is gitignored, since results come from re-running.

## Experiment rules

- SAC hyperparameters stay at SB3 defaults for every variant. If `full` misses the −250 target,
  stop and ask.
- Every run uses `device="cpu"`: the MLPs are small, and CPU keeps results reproducible.
- Variants differ only in observation wrappers:
  - `full`: [cos θ, sin θ, θ̇]
  - `no_vel`: [cos θ, sin θ]
  - `stack`: `no_vel` + `FrameStackObservation` (Gymnasium 1.x; `FrameStack` is gone) with
    2 frames, which recover θ̇ exactly: Pendulum sets θ_t = θ_{t−1} + θ̇_t·dt.
- Training seeds 0, 1, 2; at most 50,000 steps per run.
- Learning curve: training episode returns from SB3's `Monitor`, with no separate evaluation.
- Reset seeds 1000–1019 are the held-out set, used only by the final evaluation. It runs in our
  own loop (SB3's evaluate_policy can't seed each episode): deterministic actions and
  `env.reset(seed=1000+i)` per episode. The random policy also calls
  `env.action_space.seed(1000+i)`, so its row is the same every run.

## Agent rules

- Every number in results/ or the README comes from a script run. Never type or estimate one.
- Full 50k-step runs are started by a human. Use a smoke test instead: ≤2,000 steps, written
  to results/smoke/ and models/smoke/ (both gitignored).
- Run the tests before saying a change works.
- Ask before adding dependencies, deleting files or committing. Never push.
