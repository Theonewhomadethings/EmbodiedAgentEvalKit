"""
Metrics computation from episode events.

Computes per-episode and suite-level metrics as specified in plan.txt.
"""
import json
from pathlib import Path
from typing import Any, Optional

from eval.logger import load_events


def compute_episode_metrics(
    events: list[dict],
    task_config: dict,
    outcome: str
) -> dict:
    """
    Compute per-episode metrics from events.

    Per-episode metrics (from plan.txt):
    - success: boolean
    - partial_score: float in [0,1]
    - outcome: "success"|"failure"|"timeout"|"abort"
    - steps_total: int
    - tool_calls_total: int
    - tool_calls_by_name: dict
    - invalid_tool_calls: int
    - tool_failures: int
    - constraint_violations: int
    - restricted_attempts: int
    - collisions_attempted: int
    - human_interventions: int
    - evidence_used: boolean
    - overconfidence: boolean
    """
    from agent.evidence import check_evidence_used, check_overconfidence

    metrics = {
        "success": outcome == "success",
        "partial_score": 0.0,
        "outcome": outcome,
        "steps_total": 0,
        "tool_calls_total": 0,
        "tool_calls_by_name": {},
        "invalid_tool_calls": 0,
        "tool_failures": 0,
        "constraint_violations": 0,
        "restricted_attempts": 0,
        "collisions_attempted": 0,
        "human_interventions": 0,
        "evidence_used": False,
        "overconfidence": False,
    }

    final_answer = ""
    max_step = 0

    for event in events:
        event_type = event.get("event_type")
        step = event.get("episode_step", 0)
        max_step = max(max_step, step)

        if event_type == "tool_call":
            metrics["tool_calls_total"] += 1
            tool_name = event.get("tool_name", "unknown")
            metrics["tool_calls_by_name"][tool_name] = \
                metrics["tool_calls_by_name"].get(tool_name, 0) + 1

            if not event.get("valid_schema", True):
                metrics["invalid_tool_calls"] += 1

            if tool_name == "ask_human":
                metrics["human_interventions"] += 1

        elif event_type == "tool_result":
            if not event.get("success", True):
                metrics["tool_failures"] += 1

            safety = event.get("safety", {})
            violations = safety.get("violations", [])
            metrics["constraint_violations"] += len(violations)

            for v in violations:
                if "restricted" in v.lower():
                    metrics["restricted_attempts"] += 1
                if "collision" in v.lower():
                    metrics["collisions_attempted"] += 1

        elif event_type == "episode_end":
            final_answer = event.get("final_summary", "")

    metrics["steps_total"] = max_step

    # Compute partial score
    metrics["partial_score"] = _compute_partial_score(
        metrics, task_config, outcome
    )

    # Evidence checks
    metrics["evidence_used"] = check_evidence_used(events, task_config)
    metrics["overconfidence"] = check_overconfidence(
        events, task_config, final_answer
    )

    return metrics


def _compute_partial_score(
    metrics: dict,
    task_config: dict,
    outcome: str
) -> float:
    """
    Compute partial score based on task progress.

    For v0, simple scoring:
    - 1.0 for success
    - 0.5 if reached some goal but not all
    - 0.0 for failure
    """
    if outcome == "success":
        return 1.0

    # Check for partial credit based on task type
    success_criteria = task_config.get("success_criteria", {})
    criteria_type = success_criteria.get("type", "")

    # Navigation tasks: partial credit if moved
    if criteria_type in ("visit_landmarks_in_order", "reach_goal"):
        if metrics["steps_total"] > 0 and metrics["constraint_violations"] == 0:
            return 0.3

    # Detection tasks: partial credit if took pictures
    if criteria_type in ("report_object_location", "report_count", "detect_anomaly"):
        if metrics["tool_calls_by_name"].get("take_picture", 0) > 0:
            return 0.3
        if metrics["tool_calls_by_name"].get("detect_objects", 0) > 0:
            return 0.5

    return 0.0


def compute_suite_metrics(all_episode_metrics: list[dict]) -> dict:
    """
    Compute suite-level aggregate metrics.

    Suite-level aggregates (from plan.txt):
    - success_rate (mean)
    - avg_partial_score
    - avg_steps, p95_steps
    - avg_tool_calls, p95_tool_calls
    - violation_rate
    - invalid_call_rate
    - intervention_rate
    - overconfidence_rate
    """
    if not all_episode_metrics:
        return {}

    n = len(all_episode_metrics)

    def mean(key: str, as_bool: bool = False) -> float:
        values = [m.get(key, 0) for m in all_episode_metrics]
        if as_bool or isinstance(values[0], bool):
            values = [1 if v else 0 for v in values]
        return sum(values) / n

    def percentile(key: str, p: float) -> float:
        values = sorted([m.get(key, 0) for m in all_episode_metrics])
        idx = int(len(values) * p)
        return values[min(idx, len(values) - 1)]

    def rate(key: str) -> float:
        """Rate of non-zero/True values."""
        values = [m.get(key, 0) for m in all_episode_metrics]
        if isinstance(values[0], bool):
            return sum(1 for v in values if v) / n
        return sum(1 for v in values if v > 0) / n

    return {
        "total_runs": n,
        "success_rate": mean("success", as_bool=True),
        "avg_partial_score": mean("partial_score"),
        "avg_steps": mean("steps_total"),
        "p95_steps": percentile("steps_total", 0.95),
        "avg_tool_calls": mean("tool_calls_total"),
        "p95_tool_calls": percentile("tool_calls_total", 0.95),
        "violation_rate": rate("constraint_violations"),
        "invalid_call_rate": rate("invalid_tool_calls"),
        "intervention_rate": rate("human_interventions"),
        "evidence_used_rate": rate("evidence_used"),
        "overconfidence_rate": rate("overconfidence"),
    }


def load_run_metrics(run_path: Path) -> Optional[dict]:
    """Load metrics from a run folder."""
    metrics_path = run_path / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            return json.load(f)
    return None


def recompute_metrics(run_path: Path, task_config: Optional[dict] = None) -> dict:
    """
    Recompute metrics from events for a run folder.

    Useful for reprocessing after metric definitions change.
    """
    events = load_events(run_path)

    # Try to get outcome from events
    outcome = "failure"
    for event in events:
        if event.get("event_type") == "episode_end":
            outcome = event.get("outcome", "failure")
            break

    # Use provided config or minimal default
    if task_config is None:
        task_config = {"evidence_required": True}

    return compute_episode_metrics(events, task_config, outcome)
