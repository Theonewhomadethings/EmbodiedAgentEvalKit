"""
Event logging for episodes.

Produces events.jsonl with format specified in plan.txt.
"""
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


@dataclass
class EventLogger:
    """
    Logger for episode events.

    Writes append-only JSONL to events.jsonl in run folder.
    """

    run_id: str
    task_id: str
    seed: int
    run_path: Path
    prompt_version: str = "v0"
    model: Optional[str] = None

    _episode_step: int = field(default=0, init=False)
    _events_file: Any = field(default=None, init=False)

    def __post_init__(self):
        self._events_path = self.run_path / "events.jsonl"
        self._events_file = open(self._events_path, "w")

    def _common_fields(self) -> dict:
        """Get common fields for all events."""
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "seed": self.seed,
            "episode_step": self._episode_step,
            "wall_time": datetime.now().isoformat(),
        }

    def _write_event(self, event: dict):
        """Write event to JSONL file."""
        line = json.dumps(event, default=str)
        self._events_file.write(line + "\n")
        self._events_file.flush()

    def increment_step(self):
        """Increment episode step counter."""
        self._episode_step += 1

    def log_agent_message(
        self,
        role: str,
        content: str,
        phase: str = "act",
        metadata: Optional[dict] = None
    ):
        """
        Log an agent message event.

        Args:
            role: "system", "user", or "assistant"
            content: Message content
            phase: "plan", "act", "reflect", or "final"
            metadata: Additional metadata
        """
        event = {
            **self._common_fields(),
            "event_type": "agent_message",
            "role": role,
            "content": content,
            "metadata": {
                "phase": phase,
                "model": self.model,
                "prompt_version": self.prompt_version,
                **(metadata or {})
            }
        }
        self._write_event(event)

    def log_tool_call(
        self,
        tool_call_id: str,
        tool_name: str,
        args: dict,
        valid_schema: bool,
        schema_error: Optional[str] = None
    ):
        """
        Log a tool call event.

        Args:
            tool_call_id: Unique ID for this call
            tool_name: Name of the tool
            args: Arguments passed to tool
            valid_schema: Whether args passed schema validation
            schema_error: Error message if validation failed
        """
        event = {
            **self._common_fields(),
            "event_type": "tool_call",
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "args": args,
            "valid_schema": valid_schema,
            "schema_error": schema_error
        }
        self._write_event(event)
        self.increment_step()

    def log_tool_result(
        self,
        tool_call_id: str,
        tool_name: str,
        success: bool,
        result: Optional[dict] = None,
        error: Optional[dict] = None,
        safety: Optional[dict] = None
    ):
        """
        Log a tool result event.

        Args:
            tool_call_id: ID of the corresponding tool call
            tool_name: Name of the tool
            success: Whether tool execution succeeded
            result: Result data if successful
            error: Error info if failed
            safety: Safety info (allowed, violations)
        """
        event = {
            **self._common_fields(),
            "event_type": "tool_result",
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "success": success,
            "result": result,
            "error": error,
            "safety": safety or {"allowed": True, "violations": []}
        }
        self._write_event(event)

    def log_env_update(
        self,
        pose: dict,
        step_cost: int = 1,
        changed_cells: Optional[list] = None
    ):
        """
        Log an environment update event (optional, for debugging).

        Args:
            pose: Current robot pose
            step_cost: Cost of the step
            changed_cells: List of cell changes
        """
        event = {
            **self._common_fields(),
            "event_type": "env_update",
            "pose": pose,
            "step_cost": step_cost,
            "changed_cells": changed_cells or []
        }
        self._write_event(event)

    def log_episode_end(
        self,
        outcome: str,
        final_pose: dict,
        final_summary: str
    ):
        """
        Log episode end event.

        Args:
            outcome: "success", "failure", "timeout", or "abort"
            final_pose: Final robot position
            final_summary: Summary text
        """
        event = {
            **self._common_fields(),
            "event_type": "episode_end",
            "outcome": outcome,
            "final_pose": final_pose,
            "final_summary": final_summary
        }
        self._write_event(event)

    def log_metric(self, name: str, value: Any):
        """Log a metric event."""
        event = {
            **self._common_fields(),
            "event_type": "metric",
            "metric_name": name,
            "metric_value": value
        }
        self._write_event(event)

    def log_error(self, error_type: str, message: str, details: Optional[dict] = None):
        """Log an error event."""
        event = {
            **self._common_fields(),
            "event_type": "error",
            "error_type": error_type,
            "message": message,
            "details": details
        }
        self._write_event(event)

    def close(self):
        """Close the events file."""
        if self._events_file:
            self._events_file.close()
            self._events_file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def load_events(run_path: Path) -> list[dict]:
    """
    Load all events from a run folder.

    Args:
        run_path: Path to run folder

    Returns:
        List of event dicts
    """
    events_path = run_path / "events.jsonl"
    events = []

    if events_path.exists():
        with open(events_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(json.loads(line))

    return events


def validate_events(events: list[dict]) -> tuple[bool, list[str]]:
    """
    Validate that events have required fields.

    Returns (valid, list of error messages).
    """
    errors = []

    required_common = ["run_id", "task_id", "seed", "episode_step", "wall_time", "event_type"]

    for i, event in enumerate(events):
        # Check common fields
        for field in required_common:
            if field not in event:
                errors.append(f"Event {i}: missing required field '{field}'")

        # Check event-type-specific fields
        event_type = event.get("event_type")

        if event_type == "agent_message":
            for field in ["role", "content"]:
                if field not in event:
                    errors.append(f"Event {i} (agent_message): missing '{field}'")

        elif event_type == "tool_call":
            for field in ["tool_call_id", "tool_name", "args", "valid_schema"]:
                if field not in event:
                    errors.append(f"Event {i} (tool_call): missing '{field}'")

        elif event_type == "tool_result":
            for field in ["tool_call_id", "tool_name", "success"]:
                if field not in event:
                    errors.append(f"Event {i} (tool_result): missing '{field}'")

        elif event_type == "episode_end":
            for field in ["outcome", "final_pose", "final_summary"]:
                if field not in event:
                    errors.append(f"Event {i} (episode_end): missing '{field}'")

    return len(errors) == 0, errors
