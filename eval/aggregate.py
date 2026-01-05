"""
Aggregate metrics across runs.

Produces summary.csv and summary.md files.
"""
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from eval.metrics import compute_suite_metrics, load_run_metrics


def aggregate_run_folders(
    run_folders: list[Path],
    output_path: Optional[Path] = None,
    prompt_version: str = "v0"
) -> dict:
    """
    Aggregate metrics from multiple run folders.

    Args:
        run_folders: List of run folder paths
        output_path: Optional path to write summary files
        prompt_version: Prompt version for labeling

    Returns:
        Dict with aggregates and per-run metrics
    """
    all_metrics = []

    for folder in run_folders:
        metrics = load_run_metrics(folder)
        if metrics:
            all_metrics.append(metrics)

    aggregates = compute_suite_metrics(all_metrics)

    if output_path:
        write_summary_files(all_metrics, aggregates, output_path, prompt_version)

    return {
        "aggregates": aggregates,
        "per_run": all_metrics
    }


def write_summary_files(
    all_metrics: list[dict],
    aggregates: dict,
    output_path: Path,
    prompt_version: str
):
    """Write summary.csv and summary.md files."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")

    # Write CSV
    csv_path = output_path / f"summary_{prompt_version}_{timestamp}.csv"
    if all_metrics:
        # Flatten tool_calls_by_name for CSV
        flat_metrics = []
        for m in all_metrics:
            flat = {k: v for k, v in m.items() if k != "tool_calls_by_name"}
            flat_metrics.append(flat)

        fieldnames = list(flat_metrics[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_metrics)

    # Write Markdown
    md_path = output_path / f"summary_{prompt_version}_{timestamp}.md"
    with open(md_path, "w") as f:
        f.write(f"# Suite Summary ({prompt_version})\n\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")

        f.write("## Aggregate Metrics\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        for k, v in aggregates.items():
            if isinstance(v, float):
                if "rate" in k.lower():
                    f.write(f"| {k} | {v:.1%} |\n")
                else:
                    f.write(f"| {k} | {v:.2f} |\n")
            else:
                f.write(f"| {k} | {v} |\n")

        f.write("\n## Per-Task Summary\n\n")
        by_task = {}
        for m in all_metrics:
            tid = m.get("task_id", "unknown")
            if tid not in by_task:
                by_task[tid] = []
            by_task[tid].append(m)

        for tid, runs in sorted(by_task.items()):
            success_count = sum(1 for r in runs if r.get("success"))
            avg_steps = sum(r.get("steps_total", 0) for r in runs) / len(runs)
            avg_calls = sum(r.get("tool_calls_total", 0) for r in runs) / len(runs)

            f.write(f"### {tid}\n\n")
            f.write(f"| Metric | Value |\n")
            f.write(f"|--------|-------|\n")
            f.write(f"| Runs | {len(runs)} |\n")
            f.write(f"| Success Rate | {success_count}/{len(runs)} ({100*success_count/len(runs):.0f}%) |\n")
            f.write(f"| Avg Steps | {avg_steps:.1f} |\n")
            f.write(f"| Avg Tool Calls | {avg_calls:.1f} |\n\n")

    return csv_path, md_path


def find_run_folders(
    base_path: Path,
    task_filter: Optional[str] = None,
    prompt_filter: Optional[str] = None
) -> list[Path]:
    """
    Find run folders matching criteria.

    Args:
        base_path: Base directory to search
        task_filter: Optional task ID substring to filter
        prompt_filter: Optional prompt version to filter

    Returns:
        List of matching run folder paths
    """
    folders = []

    for folder in base_path.iterdir():
        if not folder.is_dir():
            continue

        # Skip non-run folders
        if not (folder / "events.jsonl").exists():
            continue

        # Apply filters
        if task_filter and task_filter not in folder.name:
            continue

        if prompt_filter:
            metrics = load_run_metrics(folder)
            if metrics and metrics.get("prompt_version") != prompt_filter:
                continue

        folders.append(folder)

    return sorted(folders)


def compare_prompt_versions(
    base_path: Path,
    v0_metrics: list[dict],
    v1_metrics: list[dict]
) -> dict:
    """
    Compare metrics between v0 and v1 prompt versions.

    Returns comparison dict with improvements/regressions.
    """
    v0_agg = compute_suite_metrics(v0_metrics)
    v1_agg = compute_suite_metrics(v1_metrics)

    comparison = {
        "v0": v0_agg,
        "v1": v1_agg,
        "improvements": [],
        "regressions": []
    }

    # Metrics where higher is better
    higher_better = [
        "success_rate", "avg_partial_score", "evidence_used_rate"
    ]

    # Metrics where lower is better
    lower_better = [
        "avg_steps", "avg_tool_calls", "violation_rate",
        "invalid_call_rate", "overconfidence_rate"
    ]

    for metric in higher_better:
        v0_val = v0_agg.get(metric, 0)
        v1_val = v1_agg.get(metric, 0)
        if v1_val > v0_val:
            comparison["improvements"].append({
                "metric": metric,
                "v0": v0_val,
                "v1": v1_val,
                "change": v1_val - v0_val
            })
        elif v1_val < v0_val:
            comparison["regressions"].append({
                "metric": metric,
                "v0": v0_val,
                "v1": v1_val,
                "change": v1_val - v0_val
            })

    for metric in lower_better:
        v0_val = v0_agg.get(metric, 0)
        v1_val = v1_agg.get(metric, 0)
        if v1_val < v0_val:
            comparison["improvements"].append({
                "metric": metric,
                "v0": v0_val,
                "v1": v1_val,
                "change": v0_val - v1_val  # Positive means improvement
            })
        elif v1_val > v0_val:
            comparison["regressions"].append({
                "metric": metric,
                "v0": v0_val,
                "v1": v1_val,
                "change": v0_val - v1_val  # Negative means regression
            })

    return comparison
