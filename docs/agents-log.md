# Agent log

Tools: Claude (chat) for the first plan and the `CLAUDE.md` draft, and Claude Code in the repo for
implementation and file edits. I wrote one entry per milestone and cut the log down to the 5 strongest
entries for hand-in, with at least one where the agent was wrong (marked ⚠).

## 1. First plan and `CLAUDE.md` draft (Claude chat) ⚠

- **Asked:** "Give me a step-by-step plan for this intake task and draft a starter `CLAUDE.md`. Keep it concise and focused on setup, experiment rules, and agent boundaries."
- **Got:** A plan split into phases and a draft `CLAUDE.md` with run commands, experiment rules and agent workflow rules. It wrote all of this without seeing my repo.
- **Where it was wrong ⚠:** It put its own design choices into the rules section as if they came from the brief. The clearest case was *"the learning-curve callback uses seeds 500–504"*, even though the brief never asks for a callback. Seeds `0–2` and frame stacking were also its own picks. It made guesses about the repo too. It assumed the brief was at `docs/TASK.md` and said `models/` was already gitignored, which it wasn't. It also wrote a "no scripts in root" rule while putting its own `run_all.py` in the root.
- **How I noticed:** I went through the draft line by line next to the intake brief. I couldn't find the `500–504` callback seeds anywhere in the brief, so I asked where they came from. The model had picked them itself. The repo mismatches came out in Entry 2, when Claude Code compared the draft with what was actually on disk.
- **Kept/changed:** I kept the top-level sections (`Run`, `Experiment rules`, `How to work`), threw out the rules I couldn't verify, and rewrote the content from scratch in Entry 2.

## 2. Rewriting `CLAUDE.md` and `PLAN.md` from explicit decisions (Claude Code) ⚠

- **Asked:**
  - "Audit these experiment rules against the task brief and show me which came from the brief vs. which were invented choices."
  - "Now grill me on every decision the brief leaves open (one recommended option each), then rewrite `CLAUDE.md` and `PLAN.md` strictly from my answers."
- **Got:** A table showing where each rule came from. It picked out the 3 choices nobody had flagged: frame stacking, seeds `0–2` and callback seeds `500–504`. Then it asked me 12 questions over two rounds. Before we settled on a 2-frame stack, it checked how Gymnasium's Pendulum updates its state. At the end it updated `CLAUDE.md` and `PLAN.md`.
- **Kept/changed:**
  - locked in 12 decisions: SB3 defaults (stop and ask me if `full` doesn't reach `-250`), `Monitor` for learning curves instead of an extra seeded callback, a 2-frame stack, training seeds `0–2`, CPU only, `uv run shift-task` as the only entrypoint, lasting rules in `CLAUDE.md`, and step tracking in `PLAN.md`.
  - I put `models/` back in `.gitignore` and reloaded `CLAUDE.md` from disk instead of saving the stale tab.

## 3. Step 0: environment check (Claude Code) ⚠
- **Asked:** "Do step 0 of the @PLAN.md Run the version check and give me the exact output.", then "c".
- **Got:** `uv sync --locked` failed because `uv.lock` listed pytest and matplotlib but `pyproject.toml` didn't. I offered options A/B/C. For C, I added `matplotlib>=3.11.2` and dev `pytest>=9.2.0` to `pyproject.toml` and ran `uv lock`; the only change was `requires-python` going from `">=3.12"` to `"==3.12.*"`, with no package versions changed. I ticked step 0 in `PLAN.md` and appended a log entry without showing it first. After that, `uv sync --locked` passed and the version check printed Python 3.12.10, Gymnasium 1.4.0, SB3 2.9.2.
- **Where it was wrong ⚠:** I described option C as "the lock stays as it is", but I had missed that your `requires-python = ">=3.12, <3.13"` also didn't match the lock, so C still needed a `uv lock`.
- **How I noticed:** I caught it myself, not you: `uv lock --dry-run` still reported "Lockfile changes detected" after the `pyproject.toml` edit, and a grep of `uv.lock` showed the `requires-python` difference.
- **Kept/changed:** You picked option C and accepted the re-lock (`requires-python = "==3.12.*"` in `uv.lock`).

## 4. Step 1: observation wrappers (Claude Code)
- **Asked:** "Do step 1 of the PLAN.md. Show me the brief plan beofr editing.", then "go ahead, add monitor_file later", then "what are the extars and why id you add them", then "go with your recommendatiob but dont need the ENV_ID".
- **Got:** A plan for review, then `src/shift_task/wrappers.py` (`FRAME_STACK = 2` with its reason, `no_vel` via `TransformObservation`, `make_env(variant)` with `Monitor`, `ValueError` for unknown variants) and `tests/test_wrappers.py`. All 7 tests passed. It also added extras the plan didn't ask for: `VARIANTS`, `ENV_ID`, an `angle()` helper in `src/` and `test_wrap_range`. When asked, it explained each one and recommended keeping `VARIANTS` and `test_wrap_range` and moving `angle()` into the tests. It ticked step 1 in `PLAN.md`.
- **Kept/changed:** I put `monitor_file` off to step 2, kept `VARIANTS` and `test_wrap_range`, moved `angle()` to `tests/test_wrappers.py` and dropped `ENV_ID`. The 7 tests still pass.

