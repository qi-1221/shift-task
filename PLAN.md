# Plan

How we work on this hand-in:

- One step per request. A step is done when every check under it passes (as a pytest test
  wherever it can be one) and, if the step has one, its smoke test runs. Then tick its box,
  stop, and tell me how to check it.
- After each step, draft an entry for `docs/agents-log.md` and show it to me before saving.
  At most 6 lines, using only what happened in the session:
  - **Asked:** my prompts, quoted exactly.
  - **Got:** what the agent did and claimed, with file names.
  - **Kept/changed:** what I accepted, corrected or undid.
  - Only if the agent was wrong (I corrected it, a test failed, or something didn't match the
    files): add ⚠ to the heading and a **How I noticed** line.
  - If you don't know my reason for something, ask instead of guessing.

## Steps
- [x] **1. Observation wrappers** (`src/shift_task/wrappers.py`)
  - `no_vel`: observation is `[cos θ, sin θ]`, shape (2,), and equals the first two entries of the
    unwrapped observation.
  - `stack`: observation shape is (2, 2); the frame count is a named constant with its one-line
    reason; θ̇ computed from the two frames (angle difference wrapped to (−π, π], divided by dt)
    matches the true θ̇ from the second step on.
  - One `make_env(variant)` builds all three variants with `Monitor` applied; an unknown variant
    raises.
- [ ] **2. Training** (`src/shift_task/train.py`)
  - SAC with SB3 defaults, `seed=` set, `device="cpu"`; model saved to
    `models/{variant}_seed{seed}.zip`.
  - `Monitor` writes training episode returns against step to `results/`.
  - The run's wall-clock time is written to `results/`.
  - Smoke test: a 2,000-step run per variant finishes and writes only to `results/smoke/` and
    `models/smoke/`.
- [ ] **3. Final evaluation** (`src/shift_task/evaluate.py`)
  - Own loop: deterministic actions, `env.reset(seed=1000+i)` for i in 0–19.
  - Evaluating the same model twice gives identical returns (a smoke model is enough).
  - Random policy seeds its action space with `1000+i`; two runs give identical returns, and the
    mean is near −1,200 (sanity check against the brief).
  - Mean and std per model, and for the random policy, written to `results/`.
- [ ] **4. Table, plot and `uv run shift-task`**
  - Table: mean ± std per seed for `full`, `no_vel`, `stack`, plus random policy (CSV + Markdown).
  - One PNG: one smoothed line per variant (mean over seeds) with a min–max band; the smoothing
    window is stated in the caption or README.
  - `shift_task:main` runs train → evaluate → table → plot, and its wall-clock time per stage is
    written to `results/`.
  - Smoke test: `uv run shift-task --smoke` runs the whole pipeline at 2,000 steps per run and
    writes a table and PNG to `results/smoke/`.
  - Needs matplotlib: ask before adding it.
  - Optional, only if time is left: skip models that already exist (never smoke ones); record the
    git commit in result files.
- [ ] **5. Full runs** (I start these)
  - `uv run shift-task`: 9 runs (3 variants × seeds 0–2) at 50,000 steps.
  - Target: every `full` seed's mean evaluation return is above −250. If not: stop and ask.
- [ ] **6. README**
  - Setup and run in one or two commands, verified from a fresh clone.
  - Time per stage, read from the timing files in `results/`.
  - Hours spent and what I'd do with one more day (mine to write).
- [ ] **7. Write-up** (mine to write; the agent reviews)
  - At most 100 words on step 4 of the brief, quoting only numbers from `results/`.
  - Part 2 answers, at most 150 words each.
  - `docs/agents-log.md`: I cut it down to the 5 best entries, at least one where the agent was
    wrong.
