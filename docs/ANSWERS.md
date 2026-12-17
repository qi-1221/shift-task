# Answers

## Part 1: what happened in step 4, and why (≤100 words)
Without θ̇, no_vel dropped to −1214.3 ± 292.7, against −154.2 ± 79.5 for full and −1209.9 ± 307.7 for the random policy (mean ± std over all evaluation episodes). With only cos θ and sin θ, the agent only sees the pendulum’s position but not which way or how fast it is moving. The agent cannot tell if pendulum needs a brake or a push. Stacking the last two observations brought the stack back to −152.7 ± 83.1. In pendulum, the angle change between frames is θ̇·dt, so the velocity can be worked out again.

# Part 2

## 1. Context

I'd give it CLAUDE.md, the brief, and only the environment files it will actually touch. the env
itself, the wrappers and their tests, so it sees the interface and can copy how we already do
things. Plotting scripts and unrelated tests I'd leave out.

I think too much context mostly hurts because the important rules get lost between everything else,
and old decisions start to look like current ones. It also costs tokens and makes
answers slower, but that's the smaller problem.

## 2. Asking well

My version:

> Improve the mean evaluation return of the full SAC agent on Pendulum-v1 (now −154.2 ± 79.5 over seeds
> 0, 1, 2). Change one hyperparameter at a time, and tell me which one and why before you run
> anything. Keep 50,000 steps and the same three training seeds. Compare versions on separate
> validation seeds; use reset seeds 1000 to 1019 only once, for the final table. Explain your plan
> first and wait.

A task is the right size for one request when it has a clear goal, avoids unrelated changes, touches only a couple of files rather than the whole codebase, and has concrete checks to verify it. Larger tasks should be split into smaller steps.

## 3. Checking the output

Reading the diff isn't enough for me, so I try to have a check that could actually fail. For an
environment: do reset() and step() return the right types and shapes, are observations inside the
observation space, do rewards and termination make sense? Gymnasium's check_env does part of this. I
also check that the agent didn't delete or weaken a test to make it pass. For my wrapper I broke it on
purpose (dropping index 0 instead of 2) and the test failed, which is what I wanted to see.

For trainin making sure env, seed and step limit are the rightones. Do short smoke run first, then a learning curve that goes
up. The random policy should land near −1,200 and give the same number twice. 

## 4. Invented numbers

The risk is that a made-up efficiency or capacity looks exactly like a real one. The code runs, the
plots look fine. Then the controller looks good in simulation and
the battery turns out undersized on the real system, which for a hospital is a bad place to find out.

I'd do physical parameters go in one config file, each with a source (datasheet, paper,
measurement), and no silent defaults in the code. CLAUDE.md says never invent a number; if there's no
source, the agent stops and asks. A hook could block commits that add numbers without a source, though
I haven't tried that. And in review I just ask where each number came from.

## 5. Permissions and risks

On its own it can read files and run test that's safe and easy to undo. Committing, adding
dependencies or deleting files needs my OK. Pushing it shouldn't do at all: the repo is public, so a
push is published straight away. Same for merging PRs, rewriting git history, changing repo settings or
running commands outside the repo. Long training runs I start myself, mostly so it doesn't block the
session for an hour.

Two things that must never end up in a prompt or a commit: secrets (API keys, tokens, passwords) and private hospital data, especially anything about patients.

## 6. Working as a team

I'd split the work so each person owns a module, which means two agents don't end up editing the same
file. Everyone works on their own branch; nobody commits to main directly.

Before starting we agree on interfaces and the folder structure, and we keep one shared CLAUDE.md so all
agents follow the same rules (changes to it get reviewed like code). Every change goes in as a small PR
that says what the agent did and what the person checked. Someone else reviews it, CI runs the tests and
a short smoke run, and an agent never merges its own PR. I haven't worked like this in a team with
agents yet, so this is how I'd start, and then adjust.
