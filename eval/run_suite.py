"""
Run a suite of tasks across multiple seeds.

Usage:
    python -m eval.run_suite --suite tasks/basic.yaml --seeds 0,1,2,3,4 --prompt v0
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import yaml

from eval.run_one import run_episode, load_task_config
from eval.metrics import compute_suite_metrics


def run_suite(
    suite_path: str,
    seeds: list[int],
    prompt_version: str,
    output_dir: str = "runs"
) -> list[dict]:
    """
    Run all tasks in a suite across all seeds.

    Returns list of metrics dicts.
    """
    with open(suite_path, "r") as f:
        suite = yaml.safe_load(f)

    tasks = suite.get("tasks", [])
    all_metrics = []

    for task in tasks:
        task_id = task["id"]
        for seed in seeds:
            print(f"Running: {task_id} seed={seed} prompt={prompt_version}")
            run_path = run_episode(task_id, seed, prompt_version, task, output_dir)

            # Load metrics from run
            metrics_path = run_path / "metrics.json"
            with open(metrics_path) as f:
                metrics = json.load(f)
            all_metrics.append(metrics)

    return all_metrics


# Using centralized compute_suite_metrics from eval.metrics


def write_summary(
    all_metrics: list[dict],
    aggregates: dict,
    output_dir: str,
    prompt_version: str
):
    """Write summary.csv and summary.md files."""
    output_path = Path(output_dir)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")

    # Write summary.csv
    csv_path = output_path / f"summary_{prompt_version}_{timestamp}.csv"
    if all_metrics:
        fieldnames = list(all_metrics[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_metrics)
    print(f"Written: {csv_path}")

    # Write summary.md
    md_path = output_path / f"summary_{prompt_version}_{timestamp}.md"
    with open(md_path, "w") as f:
        f.write(f"# Suite Summary ({prompt_version})\n\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")
        f.write("## Aggregate Metrics\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        for k, v in aggregates.items():
            if isinstance(v, float):
                f.write(f"| {k} | {v:.3f} |\n")
            else:
                f.write(f"| {k} | {v} |\n")

        f.write("\n## Per-Run Breakdown\n\n")
        if all_metrics:
            # Group by task
            by_task = {}
            for m in all_metrics:
                tid = m.get("task_id", "unknown")
                if tid not in by_task:
                    by_task[tid] = []
                by_task[tid].append(m)

            for tid, runs in by_task.items():
                success_count = sum(1 for r in runs if r.get("success"))
                f.write(f"### {tid}\n")
                f.write(f"- Runs: {len(runs)}\n")
                f.write(f"- Success: {success_count}/{len(runs)}\n")
                f.write(f"- Avg steps: {sum(r.get('steps_total', 0) for r in runs) / len(runs):.1f}\n\n")

    print(f"Written: {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Run evaluation suite")
    parser.add_argument(
        "--suite",
        required=True,
        help="Path to suite YAML file"
    )
    parser.add_argument(
        "--seeds",
        default="0,1,2,3,4",
        help="Comma-separated list of seeds"
    )
    parser.add_argument(
        "--prompt",
        choices=["v0", "v1"],
        default="v0",
        help="Prompt version to use"
    )
    parser.add_argument(
        "--output-dir",
        default="runs",
        help="Base directory for outputs"
    )

    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]

    print(f"Running suite: {args.suite}")
    print(f"Seeds: {seeds}")
    print(f"Prompt version: {args.prompt}")
    print()

    all_metrics = run_suite(args.suite, seeds, args.prompt, args.output_dir)
    aggregates = compute_suite_metrics(all_metrics)
    write_summary(all_metrics, aggregates, args.output_dir, args.prompt)

    print("\n" + "=" * 50)
    print("Suite Summary")
    print("=" * 50)
    print(f"Total runs: {aggregates.get('total_runs', 0)}")
    print(f"Success rate: {aggregates.get('success_rate', 0):.1%}")
    print(f"Avg steps: {aggregates.get('avg_steps', 0):.1f}")
    print(f"Evidence used: {aggregates.get('evidence_used_rate', 0):.1%}")
    print(f"Overconfidence: {aggregates.get('overconfidence_rate', 0):.1%}")


if __name__ == "__main__":
    main()
