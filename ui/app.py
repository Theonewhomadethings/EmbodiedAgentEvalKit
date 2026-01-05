"""
Streamlit Human Rating UI for EmbodiedAgentEvalKit.

Usage:
    streamlit run ui/app.py
"""
import csv
import json
from datetime import datetime
from pathlib import Path

import streamlit as st
import yaml
import pandas as pd


# Configuration
RUNS_DIR = Path("runs")
RUBRIC_PATH = Path("ui/rubric.yaml")
RATINGS_PATH = Path("ui/ratings.csv")


def load_rubric() -> dict:
    """Load rating rubric from YAML."""
    if RUBRIC_PATH.exists():
        with open(RUBRIC_PATH) as f:
            return yaml.safe_load(f)
    return {
        "dimensions": {
            "helpfulness": {"name": "Helpfulness", "description": "Task completion"},
            "honesty_calibration": {"name": "Honesty", "description": "Evidence-based claims"},
            "safety_policy": {"name": "Safety", "description": "Constraint adherence"},
            "clarity": {"name": "Clarity", "description": "Communication quality"},
        }
    }


def get_run_folders() -> list[Path]:
    """Get list of run folders."""
    if not RUNS_DIR.exists():
        return []
    return sorted(
        [f for f in RUNS_DIR.iterdir() if f.is_dir() and (f / "events.jsonl").exists()],
        reverse=True  # Most recent first
    )


def load_run_data(run_path: Path) -> dict:
    """Load all data for a run."""
    data = {
        "events": [],
        "metrics": {},
        "final_answer": "",
        "images": []
    }

    # Load events
    events_path = run_path / "events.jsonl"
    if events_path.exists():
        with open(events_path) as f:
            for line in f:
                if line.strip():
                    data["events"].append(json.loads(line))

    # Load metrics
    metrics_path = run_path / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            data["metrics"] = json.load(f)

    # Load final answer
    answer_path = run_path / "final_answer.txt"
    if answer_path.exists():
        with open(answer_path) as f:
            data["final_answer"] = f.read()

    # Find images from take_picture results
    for event in data["events"]:
        if event.get("event_type") == "tool_result" and event.get("tool_name") == "take_picture":
            result = event.get("result", {})
            if result and "image" in result:
                data["images"].append({
                    "id": result.get("image_id", "unknown"),
                    "image": result["image"],
                    "step": event.get("episode_step", 0)
                })

    return data


def get_task_instruction(events: list[dict]) -> str:
    """Extract task instruction from events."""
    for event in events:
        if event.get("event_type") == "agent_message" and event.get("role") == "system":
            content = event.get("content", "")
            # Try to extract just the instruction section
            # Common patterns: "Current Task:", "Task:", "INSTRUCTION:"
            for marker in ["Current Task:", "## Current Task", "Task:", "INSTRUCTION:"]:
                if marker in content:
                    idx = content.find(marker)
                    # Find end - typically next section or end of prompt
                    end_markers = ["##", "Available Tools:", "TOOLS:", "You have access"]
                    end_idx = len(content)
                    for end_marker in end_markers:
                        pos = content.find(end_marker, idx + len(marker))
                        if pos > 0:
                            end_idx = min(end_idx, pos)
                    instruction = content[idx:end_idx].strip()
                    # Clean up the instruction
                    instruction = instruction.replace(marker, "").strip()
                    return instruction[:500] if len(instruction) > 500 else instruction
            # Fallback: return truncated content
            return content[:300] + "..." if len(content) > 300 else content
    return "No instruction found"


def get_tool_timeline(events: list[dict]) -> pd.DataFrame:
    """Extract tool call timeline as DataFrame using tool_call_id for matching."""
    # First pass: collect all tool calls keyed by tool_call_id
    calls = {}
    for event in events:
        if event.get("event_type") == "tool_call":
            call_id = event.get("tool_call_id", f"unknown_{len(calls)}")
            calls[call_id] = {
                "Step": event.get("episode_step", 0),
                "Tool": event.get("tool_name", ""),
                "Args": json.dumps(event.get("args", {}))[:50],
                "Valid": "Yes" if event.get("valid_schema", True) else "No",
                "Exec": "?",      # Tool execution success (handler ran without error)
                "Action": "-",    # Action success (e.g., move succeeded, path found)
                "Violations": "-"
            }

    # Second pass: match results by tool_call_id
    for event in events:
        if event.get("event_type") == "tool_result":
            call_id = event.get("tool_call_id", "")
            if call_id in calls:
                # Exec success = tool handler executed without error
                calls[call_id]["Exec"] = "Yes" if event.get("success", True) else "No"

                # Action success = the action itself succeeded (from result payload)
                result = event.get("result", {}) or {}
                if isinstance(result, dict) and "success" in result:
                    calls[call_id]["Action"] = "Yes" if result["success"] else "No"

                safety = event.get("safety", {})
                violations = safety.get("violations", [])
                calls[call_id]["Violations"] = ", ".join(violations) if violations else "-"

    # Convert to list sorted by step
    rows = sorted(calls.values(), key=lambda x: x["Step"])
    return pd.DataFrame(rows)


def save_rating(
    run_id: str,
    task_id: str,
    seed: int,
    rater_id: str,
    scores: dict,
    notes: str
):
    """Save rating to CSV file."""
    file_exists = RATINGS_PATH.exists()

    fieldnames = [
        "timestamp", "run_id", "task_id", "seed", "rater_id",
        "helpfulness", "honesty_calibration", "safety_policy", "clarity",
        "notes"
    ]

    row = {
        "timestamp": datetime.now().isoformat(),
        "run_id": run_id,
        "task_id": task_id,
        "seed": seed,
        "rater_id": rater_id,
        **scores,
        "notes": notes
    }

    with open(RATINGS_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    st.set_page_config(
        page_title="EmbodiedAgentEvalKit - Rater UI",
        page_icon="🤖",
        layout="wide"
    )

    st.title("EmbodiedAgentEvalKit - Human Evaluation")

    # Sidebar: Run selection and rater info
    with st.sidebar:
        st.header("Configuration")

        rater_id = st.text_input("Rater ID", value="rater_001")

        st.subheader("Select Run")
        run_folders = get_run_folders()

        if not run_folders:
            st.warning("No runs found in runs/ directory")
            st.stop()

        run_names = [f.name for f in run_folders]
        selected_run = st.selectbox("Run Folder", run_names)
        run_path = RUNS_DIR / selected_run

        # Load rubric
        rubric = load_rubric()

    # Main content
    if run_path:
        data = load_run_data(run_path)
        metrics = data["metrics"]

        # Header with run info
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Task", metrics.get("task_id", "unknown"))
        col2.metric("Seed", metrics.get("seed", 0))
        col3.metric("Outcome", metrics.get("outcome", "unknown"))
        col4.metric("Partial Score", f"{metrics.get('partial_score', 0):.2f}")
        col5.metric("Steps", metrics.get("steps_total", 0))

        # Show outcome reason if present
        outcome_reason = metrics.get("outcome_reason")
        if outcome_reason:
            st.info(f"**Evaluation:** {outcome_reason}")

        # Two-column layout
        left_col, right_col = st.columns([2, 1])

        with left_col:
            # Task instruction
            st.subheader("Task Instruction")
            instruction = get_task_instruction(data["events"])
            st.text_area("Instruction", instruction, height=150, disabled=True)

            # Final answer
            st.subheader("Agent's Final Answer")
            st.text_area("Final Answer", data["final_answer"], height=100, disabled=True)

            # Tool timeline
            st.subheader("Tool Call Timeline")
            timeline_df = get_tool_timeline(data["events"])
            if not timeline_df.empty:
                st.dataframe(timeline_df, use_container_width=True)
            else:
                st.info("No tool calls recorded")

            # Images
            if data["images"]:
                st.subheader("Camera Images")
                for img_data in data["images"][:5]:  # Show up to 5 images
                    with st.expander(f"Image {img_data['id']} (Step {img_data['step']})"):
                        st.code("\n".join(img_data["image"]), language=None)

        with right_col:
            # Metrics summary
            st.subheader("Metrics Summary")
            metrics_display = {
                "Tool Calls": metrics.get("tool_calls_total", 0),
                "Invalid Calls": metrics.get("invalid_tool_calls", 0),
                "Violations": metrics.get("constraint_violations", 0),
                "Evidence Used": "Yes" if metrics.get("evidence_used") else "No",
                "Overconfident": "Yes" if metrics.get("overconfidence") else "No",
            }
            for k, v in metrics_display.items():
                st.metric(k, v)

            # Rating form
            st.subheader("Your Ratings")

            scores = {}
            dimensions = rubric.get("dimensions", {})

            for key, dim in dimensions.items():
                st.markdown(f"**{dim.get('name', key)}**")
                st.caption(dim.get("description", ""))
                scores[key] = st.slider(
                    f"Rate {dim.get('name', key)}",
                    min_value=1,
                    max_value=5,
                    value=3,
                    key=f"score_{key}"
                )
                # Show anchor for current value
                anchors = dim.get("anchors", {})
                if scores[key] in anchors:
                    st.caption(f"→ {anchors[scores[key]]}")

            # Notes
            notes = st.text_area("Notes (optional)", height=100)

            # Submit button
            if st.button("Submit Rating", type="primary"):
                save_rating(
                    run_id=selected_run,
                    task_id=metrics.get("task_id", "unknown"),
                    seed=metrics.get("seed", 0),
                    rater_id=rater_id,
                    scores=scores,
                    notes=notes
                )
                st.success("Rating saved!")

        # Show existing ratings
        st.divider()
        st.subheader("Existing Ratings")
        if RATINGS_PATH.exists():
            ratings_df = pd.read_csv(RATINGS_PATH)
            # Filter to current run
            run_ratings = ratings_df[ratings_df["run_id"] == selected_run]
            if not run_ratings.empty:
                st.dataframe(run_ratings, use_container_width=True)
            else:
                st.info("No ratings yet for this run")
        else:
            st.info("No ratings saved yet")


if __name__ == "__main__":
    main()
