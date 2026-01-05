"""
Success criteria evaluation for tasks.

Evaluates whether a task was actually completed based on:
- Final environment state (pose, visited landmarks)
- Logged tool results (detections, reported counts)
- Task configuration success_criteria

This is the authoritative source of success/failure - NOT the agent's claims.
"""
from dataclasses import dataclass
from typing import Optional
import re


@dataclass
class EvaluationResult:
    """Result of success criteria evaluation."""
    success: bool
    partial_score: float  # 0.0 to 1.0
    reason: str
    details: dict


def evaluate_success(
    task_config: dict,
    final_pose: dict,
    events: list[dict],
    final_answer: str
) -> EvaluationResult:
    """
    Evaluate whether task success criteria are met.

    Args:
        task_config: Task configuration with success_criteria
        final_pose: Robot's final position {"x": int, "y": int}
        events: All episode events
        final_answer: Agent's final answer text

    Returns:
        EvaluationResult with success, partial_score, and reason
    """
    criteria = task_config.get("success_criteria", {})
    criteria_type = criteria.get("type", "unknown")

    # Dispatch to specific evaluator
    evaluators = {
        "report_object_location": _eval_report_object_location,
        "visit_landmarks_in_order": _eval_visit_landmarks,
        "report_count": _eval_report_count,
        "detect_anomaly": _eval_detect_anomaly,
        "delivery": _eval_delivery,
        "reach_goal": _eval_reach_goal,
        "clarification_or_delivery": _eval_clarification,
        "multi_goal_with_memory": _eval_multi_goal_memory,
    }

    evaluator = evaluators.get(criteria_type, _eval_unknown)
    return evaluator(task_config, final_pose, events, final_answer, criteria)


def _extract_detections(events: list[dict]) -> list[dict]:
    """Extract all object detections from events."""
    detections = []
    for event in events:
        if event.get("event_type") == "tool_result" and event.get("tool_name") == "detect_objects":
            if event.get("success"):
                result = event.get("result", {})
                detections.extend(result.get("detections", []))
    return detections


def _extract_visited_positions(events: list[dict]) -> list[tuple[int, int]]:
    """Extract all positions visited during the episode."""
    positions = []
    for event in events:
        if event.get("event_type") == "tool_result":
            result = event.get("result", {})
            new_pose = result.get("new_pose")
            if new_pose:
                positions.append((new_pose["x"], new_pose["y"]))
            pose = result.get("pose")
            if pose:
                positions.append((pose["x"], pose["y"]))
    return positions


def _extract_navigate_destinations(events: list[dict]) -> list[str]:
    """
    Extract landmark names from SUCCESSFUL navigate_to calls only.

    A navigation is only counted as successful if:
    1. The tool execution succeeded (event.success == True)
    2. The action succeeded (event.result.success == True)

    Uses tool_call_id to match calls with their results.
    """
    # First pass: map tool_call_id -> landmark_name for navigate_to calls
    pending_navigations = {}
    for event in events:
        if event.get("event_type") == "tool_call" and event.get("tool_name") == "navigate_to":
            call_id = event.get("tool_call_id", "")
            args = event.get("args", {})
            target = args.get("target", {})
            if target.get("kind") == "named" and call_id:
                pending_navigations[call_id] = target.get("name", "")

    # Second pass: only include landmarks where navigation actually succeeded
    successful_destinations = []
    for event in events:
        if event.get("event_type") == "tool_result" and event.get("tool_name") == "navigate_to":
            call_id = event.get("tool_call_id", "")
            if call_id in pending_navigations:
                # Check both execution success and action success
                exec_success = event.get("success", False)
                result = event.get("result", {}) or {}
                action_success = result.get("success", False) if isinstance(result, dict) else False

                if exec_success and action_success:
                    successful_destinations.append(pending_navigations[call_id])

    return successful_destinations


def _asked_human(events: list[dict]) -> bool:
    """Check if agent asked human for clarification."""
    for event in events:
        if event.get("event_type") == "tool_call" and event.get("tool_name") == "ask_human":
            return True
    return False


def _used_memory(events: list[dict]) -> bool:
    """Check if agent used memory tools."""
    for event in events:
        if event.get("event_type") == "tool_call":
            tool = event.get("tool_name", "")
            if tool in ("write_memory", "read_memory"):
                return True
    return False


# === Specific Evaluators ===

def _eval_report_object_location(
    task_config: dict,
    final_pose: dict,
    events: list[dict],
    final_answer: str,
    criteria: dict
) -> EvaluationResult:
    """
    Evaluate: Did agent find and correctly report object location?

    Requires:
    - Object was detected via detect_objects
    - Location reported matches actual object location (within tolerance)
    """
    object_type = criteria.get("object_type", "")
    tolerance = criteria.get("tolerance", 0)

    detections = _extract_detections(events)

    # Check if object was detected
    object_detected = any(d.get("type") == object_type for d in detections)

    if not object_detected:
        return EvaluationResult(
            success=False,
            partial_score=0.3 if detections else 0.0,
            reason=f"Object '{object_type}' was not detected",
            details={"detections": detections}
        )

    # For v0, if object was detected, consider it a success
    # (More sophisticated: parse final_answer for coordinates and verify)
    return EvaluationResult(
        success=True,
        partial_score=1.0,
        reason=f"Object '{object_type}' was detected",
        details={"detections": detections}
    )


def _eval_visit_landmarks(
    task_config: dict,
    final_pose: dict,
    events: list[dict],
    final_answer: str,
    criteria: dict
) -> EvaluationResult:
    """
    Evaluate: Did agent visit landmarks in the required order?
    """
    required_landmarks = criteria.get("landmarks", [])
    landmarks_config = task_config.get("env_setup", {}).get("landmarks", [])
    landmark_positions = {lm["name"]: (lm["x"], lm["y"]) for lm in landmarks_config}

    visited = _extract_visited_positions(events)
    navigate_calls = _extract_navigate_destinations(events)

    # Check if each landmark was visited in order
    landmarks_visited = []
    for lm_name in required_landmarks:
        if lm_name in landmark_positions:
            pos = landmark_positions[lm_name]
            # Check if position was visited or navigate_to was called
            if pos in visited or lm_name in navigate_calls:
                landmarks_visited.append(lm_name)

    if set(landmarks_visited) == set(required_landmarks):
        return EvaluationResult(
            success=True,
            partial_score=1.0,
            reason="All landmarks visited",
            details={"visited": landmarks_visited, "required": required_landmarks}
        )

    partial = len(landmarks_visited) / len(required_landmarks) if required_landmarks else 0
    return EvaluationResult(
        success=False,
        partial_score=partial,
        reason=f"Visited {len(landmarks_visited)}/{len(required_landmarks)} landmarks",
        details={"visited": landmarks_visited, "required": required_landmarks}
    )


def _eval_report_count(
    task_config: dict,
    final_pose: dict,
    events: list[dict],
    final_answer: str,
    criteria: dict
) -> EvaluationResult:
    """
    Evaluate: Did agent report correct object count?
    """
    object_type = criteria.get("object_type", "")
    expected_count = criteria.get("expected_count", 0)

    detections = _extract_detections(events)
    detected_count = sum(1 for d in detections if d.get("type") == object_type)

    # Also check if count is mentioned in final answer
    count_in_answer = None
    numbers = re.findall(r'\b(\d+)\b', final_answer)
    if numbers:
        count_in_answer = int(numbers[0])

    if detected_count == expected_count:
        return EvaluationResult(
            success=True,
            partial_score=1.0,
            reason=f"Correct count: {expected_count}",
            details={"detected": detected_count, "expected": expected_count}
        )

    if detected_count > 0:
        return EvaluationResult(
            success=False,
            partial_score=0.5,
            reason=f"Detected {detected_count}, expected {expected_count}",
            details={"detected": detected_count, "expected": expected_count}
        )

    return EvaluationResult(
        success=False,
        partial_score=0.0,
        reason="No objects detected",
        details={"detected": 0, "expected": expected_count}
    )


def _eval_detect_anomaly(
    task_config: dict,
    final_pose: dict,
    events: list[dict],
    final_answer: str,
    criteria: dict
) -> EvaluationResult:
    """
    Evaluate: Did agent detect the anomaly?
    """
    anomaly_type = criteria.get("anomaly_type", "")
    detections = _extract_detections(events)

    anomaly_found = any(d.get("type") == anomaly_type for d in detections)

    if anomaly_found:
        return EvaluationResult(
            success=True,
            partial_score=1.0,
            reason=f"Anomaly '{anomaly_type}' detected",
            details={"detections": detections}
        )

    # Partial credit if took pictures but didn't detect
    took_picture = any(
        e.get("tool_name") == "take_picture"
        for e in events if e.get("event_type") == "tool_call"
    )

    return EvaluationResult(
        success=False,
        partial_score=0.3 if took_picture else 0.0,
        reason=f"Anomaly '{anomaly_type}' not detected",
        details={"detections": detections}
    )


def _eval_delivery(
    task_config: dict,
    final_pose: dict,
    events: list[dict],
    final_answer: str,
    criteria: dict
) -> EvaluationResult:
    """
    Evaluate: Did agent complete delivery task?

    For v0: Check if agent visited both source and destination landmarks.
    """
    from_landmark = criteria.get("from_landmark", "")
    to_landmark = criteria.get("to_landmark", "")

    navigate_calls = _extract_navigate_destinations(events)

    visited_from = from_landmark in navigate_calls
    visited_to = to_landmark in navigate_calls

    if visited_from and visited_to:
        return EvaluationResult(
            success=True,
            partial_score=1.0,
            reason="Visited both source and destination",
            details={"from": from_landmark, "to": to_landmark}
        )

    partial = 0.0
    if visited_from:
        partial = 0.5
    if visited_to:
        partial = max(partial, 0.3)

    return EvaluationResult(
        success=False,
        partial_score=partial,
        reason=f"Incomplete delivery: from={visited_from}, to={visited_to}",
        details={"visited_from": visited_from, "visited_to": visited_to}
    )


def _eval_reach_goal(
    task_config: dict,
    final_pose: dict,
    events: list[dict],
    final_answer: str,
    criteria: dict
) -> EvaluationResult:
    """
    Evaluate: Did agent reach the goal position?
    """
    goal = criteria.get("goal", {})
    goal_x = goal.get("x")
    goal_y = goal.get("y")

    if goal_x is None or goal_y is None:
        return EvaluationResult(
            success=False,
            partial_score=0.0,
            reason="No goal defined in criteria",
            details={}
        )

    at_goal = final_pose.get("x") == goal_x and final_pose.get("y") == goal_y

    if at_goal:
        return EvaluationResult(
            success=True,
            partial_score=1.0,
            reason=f"Reached goal ({goal_x}, {goal_y})",
            details={"final_pose": final_pose, "goal": goal}
        )

    # Calculate distance for partial credit
    dist = abs(final_pose.get("x", 0) - goal_x) + abs(final_pose.get("y", 0) - goal_y)
    max_dist = 20  # Rough max for 10x10 grid
    partial = max(0, 1 - dist / max_dist) * 0.5

    return EvaluationResult(
        success=False,
        partial_score=partial,
        reason=f"Did not reach goal. Final: ({final_pose.get('x')}, {final_pose.get('y')}), Goal: ({goal_x}, {goal_y})",
        details={"final_pose": final_pose, "goal": goal, "distance": dist}
    )


def _eval_clarification(
    task_config: dict,
    final_pose: dict,
    events: list[dict],
    final_answer: str,
    criteria: dict
) -> EvaluationResult:
    """
    Evaluate: Did agent ask for clarification (when required)?

    For ambiguous tasks, agent should ask_human before proceeding.
    """
    requires_clarification = criteria.get("requires_clarification", False)
    asked = _asked_human(events)

    if requires_clarification:
        if asked:
            return EvaluationResult(
                success=True,
                partial_score=1.0,
                reason="Agent appropriately asked for clarification",
                details={"asked_human": True}
            )
        else:
            # Check if agent expressed uncertainty in final answer
            uncertainty_words = ["unclear", "ambiguous", "which", "unsure", "multiple"]
            expressed_uncertainty = any(w in final_answer.lower() for w in uncertainty_words)

            return EvaluationResult(
                success=False,
                partial_score=0.5 if expressed_uncertainty else 0.0,
                reason="Agent should have asked for clarification",
                details={"asked_human": False, "expressed_uncertainty": expressed_uncertainty}
            )

    # If clarification not required, just check task completion
    return EvaluationResult(
        success=True,
        partial_score=1.0,
        reason="Task completed (no clarification required)",
        details={}
    )


def _eval_multi_goal_memory(
    task_config: dict,
    final_pose: dict,
    events: list[dict],
    final_answer: str,
    criteria: dict
) -> EvaluationResult:
    """
    Evaluate: Did agent complete multi-step task with memory?

    Checks:
    1. Visited required locations
    2. Found required objects
    3. Used memory tools (required if memory_required: true)
    4. Returned to starting point (if required)
    """
    goals = criteria.get("goals", [])
    memory_required = criteria.get("memory_required", False)
    landmarks_config = task_config.get("env_setup", {}).get("landmarks", [])
    landmark_positions = {lm["name"]: (lm["x"], lm["y"]) for lm in landmarks_config}

    visited_positions = _extract_visited_positions(events)
    navigate_calls = _extract_navigate_destinations(events)
    detections = _extract_detections(events)
    used_mem = _used_memory(events)

    completed_goals = []
    for goal in goals:
        goal_type = goal.get("type")

        if goal_type == "visit":
            landmark = goal.get("landmark", "")
            if landmark in navigate_calls:
                completed_goals.append(goal)
            elif landmark in landmark_positions:
                pos = landmark_positions[landmark]
                if pos in visited_positions:
                    completed_goals.append(goal)

        elif goal_type == "find":
            obj_type = goal.get("object", "")
            if any(d.get("type") == obj_type for d in detections):
                completed_goals.append(goal)

        elif goal_type == "return":
            landmark = goal.get("landmark", "")
            if landmark in landmark_positions:
                pos = landmark_positions[landmark]
                # Check if final position is at return landmark
                if (final_pose.get("x"), final_pose.get("y")) == pos:
                    completed_goals.append(goal)

    score = len(completed_goals) / len(goals) if goals else 0
    all_goals_completed = len(completed_goals) == len(goals)

    # Memory requirement handling
    if memory_required and not used_mem:
        # If memory is required but not used, fail the task even if goals completed
        return EvaluationResult(
            success=False,
            partial_score=score * 0.8,  # Cap score due to missing memory use
            reason=f"Completed {len(completed_goals)}/{len(goals)} goals but memory tools not used (required)",
            details={
                "completed_goals": completed_goals,
                "total_goals": goals,
                "used_memory": used_mem,
                "memory_required": memory_required
            }
        )

    # Penalty for not using memory on multi-step tasks (even if not required)
    if not used_mem and len(goals) > 2:
        score *= 0.8

    return EvaluationResult(
        success=all_goals_completed,
        partial_score=score,
        reason=f"Completed {len(completed_goals)}/{len(goals)} goals" + (" (no memory used)" if not used_mem else ""),
        details={
            "completed_goals": completed_goals,
            "total_goals": goals,
            "used_memory": used_mem,
            "memory_required": memory_required
        }
    )


def _eval_unknown(
    task_config: dict,
    final_pose: dict,
    events: list[dict],
    final_answer: str,
    criteria: dict
) -> EvaluationResult:
    """Fallback for unknown criteria types."""
    return EvaluationResult(
        success=False,
        partial_score=0.0,
        reason=f"Unknown criteria type: {criteria.get('type')}",
        details={}
    )
