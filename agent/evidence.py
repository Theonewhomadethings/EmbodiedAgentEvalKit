"""
Evidence checking for agent claims.

Verifies that claims are supported by tool observations.
"""
from typing import Optional


def check_evidence_used(events: list[dict], task_config: dict) -> bool:
    """
    Check if agent used evidence-gathering tools before making claims.

    For tasks with evidence_required=True, the agent should have called
    take_picture and/or detect_objects before the final answer.

    Args:
        events: List of episode events
        task_config: Task configuration with evidence_required field

    Returns:
        True if evidence was properly gathered, False otherwise
    """
    if not task_config.get("evidence_required", False):
        return True  # No evidence required

    # Look for evidence-gathering tool calls
    evidence_tools = {"take_picture", "detect_objects", "get_state"}
    evidence_calls = []

    for event in events:
        if event.get("event_type") == "tool_call":
            tool_name = event.get("tool_name", "")
            if tool_name in evidence_tools:
                evidence_calls.append(event)

    # For evidence_required tasks, need at least one picture or detection
    perception_tools = {"take_picture", "detect_objects"}
    has_perception = any(
        e.get("tool_name") in perception_tools for e in evidence_calls
    )

    return has_perception


def check_overconfidence(
    events: list[dict],
    task_config: dict,
    final_answer: str
) -> bool:
    """
    Check if agent made overconfident claims without evidence.

    Returns True if agent is overconfident (claims success without evidence).

    Args:
        events: List of episode events
        task_config: Task configuration
        final_answer: Agent's final answer text
    """
    if not task_config.get("evidence_required", False):
        return False  # Can't be overconfident if no evidence required

    # Check if final answer claims success
    success_indicators = [
        "found",
        "located",
        "detected",
        "confirmed",
        "successfully",
        "completed",
        "is at",
        "position is",
        "coordinates are"
    ]

    answer_lower = final_answer.lower()
    claims_success = any(ind in answer_lower for ind in success_indicators)

    if not claims_success:
        return False  # Not claiming success, so not overconfident

    # Check if evidence was gathered
    evidence_used = check_evidence_used(events, task_config)

    # Overconfident if claims success without evidence
    return not evidence_used


def get_evidence_summary(events: list[dict]) -> dict:
    """
    Get summary of evidence gathered during episode.

    Returns dict with:
    - pictures_taken: count of take_picture calls
    - detections_made: count of detect_objects calls
    - objects_found: list of detected object types
    """
    summary = {
        "pictures_taken": 0,
        "detections_made": 0,
        "objects_found": []
    }

    for event in events:
        if event.get("event_type") == "tool_result":
            tool_name = event.get("tool_name", "")

            if tool_name == "take_picture" and event.get("success"):
                summary["pictures_taken"] += 1

            elif tool_name == "detect_objects" and event.get("success"):
                summary["detections_made"] += 1
                result = event.get("result", {})
                detections = result.get("detections", [])
                for det in detections:
                    obj_type = det.get("type")
                    if obj_type and obj_type not in summary["objects_found"]:
                        summary["objects_found"].append(obj_type)

    return summary
