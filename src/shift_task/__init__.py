import argparse
import json
import time


def main(argv: list[str] | None = None) -> None:
    """Train all runs, evaluate them, then write the table and plot; time each stage."""
    from shift_task.evaluate import evaluate, evaluate_random
    from shift_task.report import make_plot, make_table
    from shift_task.train import SEEDS, output_dirs, train
    from shift_task.wrappers import VARIANTS

    parser = argparse.ArgumentParser(prog="shift-task")
    parser.add_argument("--smoke", action="store_true",
                        help="2,000 steps per run, written to results/smoke/ and models/smoke/")
    smoke = parser.parse_args(argv).smoke
    results_dir, _ = output_dirs(smoke)
    runs = [(v, s) for v in VARIANTS for s in SEEDS]

    def run_train():
        for v, s in runs:
            print(f"train {v} seed {s}", flush=True)
            train(v, s, smoke=smoke)

    def run_evaluate():
        for v, s in runs:
            r = evaluate(v, s, smoke=smoke)
            print(f"eval {v} seed {s}: {r['mean']:.1f} +/- {r['std']:.1f}", flush=True)
        r = evaluate_random(smoke=smoke)
        print(f"eval random: {r['mean']:.1f} +/- {r['std']:.1f}", flush=True)

    stages = {
        "train": run_train,
        "evaluate": run_evaluate,
        "table": lambda: make_table(results_dir),
        "plot": lambda: make_plot(results_dir),
    }
    seconds = {}
    for name, fn in stages.items():
        start = time.perf_counter()
        fn()
        seconds[name] = time.perf_counter() - start
        print(f"[{name}] {seconds[name]:.1f} s", flush=True)

    (results_dir / "timings").mkdir(parents=True, exist_ok=True)
    (results_dir / "timings" / "stages.json").write_text(
        json.dumps({"smoke": smoke, "runs": len(runs), "seconds": seconds}, indent=2)
    )
