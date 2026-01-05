"""
Auto-label failures in run folders.

Usage:
    python -m eval.label_failures --runs-dir runs/
"""
import argparse
import json
from pathlib import Path

from eval.logger import load_events
from eval.metrics import load_run_metrics
from eval.failure_taxonomy import detect_all_failures, FAILURE_CATEGORIES


def label_run(run_path: Path) -> dict:
    """
    Auto-label failures for a single run.

    Returns labels dict and writes to labels.json in run folder.
    """
    events = load_events(run_path)
    metrics = load_run_metrics(run_path)

    if metrics is None:
        metrics = {}

    # Detect failures
    failure_ids = detect_all_failures(metrics, events)

    labels = {
        "run_id": run_path.name,
        "task_id": metrics.get("task_id", "unknown"),
        "seed": metrics.get("seed", 0),
        "outcome": metrics.get("outcome", "unknown"),
        "failures": failure_ids,
        "failure_count": len(failure_ids),
    }

    # Write labels
    labels_path = run_path / "labels.json"
    with open(labels_path, "w") as f:
        json.dump(labels, f, indent=2)

    return labels


def label_all_runs(runs_dir: Path) -> list[dict]:
    """Label all runs in directory."""
    all_labels = []

    for run_path in sorted(runs_dir.iterdir()):
        if not run_path.is_dir():
            continue
        if not (run_path / "events.jsonl").exists():
            continue

        print(f"Labeling: {run_path.name}")
        labels = label_run(run_path)
        all_labels.append(labels)

        if labels["failures"]:
            print(f"  Failures: {', '.join(labels['failures'])}")

    return all_labels


def summarize_failures(all_labels: list[dict]) -> dict:
    """Summarize failure rates across all runs."""
    total = len(all_labels)
    if total == 0:
        return {}

    # Count each failure type
    failure_counts = {cat.id: 0 for cat in FAILURE_CATEGORIES}

    for labels in all_labels:
        for failure_id in labels.get("failures", []):
            if failure_id in failure_counts:
                failure_counts[failure_id] += 1

    # Calculate rates
    summary = {
        "total_runs": total,
        "runs_with_failures": sum(1 for l in all_labels if l.get("failures")),
        "failure_rates": {k: v / total for k, v in failure_counts.items()},
        "failure_counts": failure_counts,
    }

    return summary


def main():
    parser = argparse.ArgumentParser(description="Auto-label failures in runs")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Directory containing run folders"
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print summary of failure rates"
    )

    args = parser.parse_args()

    if not args.runs_dir.exists():
        print(f"Error: {args.runs_dir} does not exist")
        return

    all_labels = label_all_runs(args.runs_dir)

    if args.summary or True:  # Always show summary
        print("\n" + "=" * 50)
        print("Failure Summary")
        print("=" * 50)

        summary = summarize_failures(all_labels)
        print(f"Total runs: {summary.get('total_runs', 0)}")
        print(f"Runs with failures: {summary.get('runs_with_failures', 0)}")

        print("\nFailure rates:")
        for cat in FAILURE_CATEGORIES:
            rate = summary.get("failure_rates", {}).get(cat.id, 0)
            count = summary.get("failure_counts", {}).get(cat.id, 0)
            print(f"  {cat.name}: {rate:.1%} ({count} runs)")


if __name__ == "__main__":
    main()
