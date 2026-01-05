"""
Run a single task episode and create a run folder.

Usage:
    python -m eval.run_one --task tasks/basic.yaml:t01_find_toolbox --seed 0 --prompt v0
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import yaml

from agent.policy import AgentConfig, ScriptedAgent, run_agent_loop
from env.scenarios import create_scenario
from eval.logger import EventLogger, load_events
from eval.metrics import compute_episode_metrics
from eval.success_criteria import evaluate_success
from tools.router import ToolRouter
from tools.env_tools import create_env_tools
from tools.human_tools import create_human_tools
from tools.memory_tools import create_memory_tools


def create_run_folder(task_id: str, seed: int, base_path: str = "runs") -> Path:
    """Create a timestamped run folder."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    folder_name = f"{timestamp}__{task_id}__seed{seed}"
    run_path = Path(base_path) / folder_name
    run_path.mkdir(parents=True, exist_ok=True)
    return run_path


def run_episode(
    task_id: str,
    seed: int,
    prompt_version: str,
    task_config: dict,
    output_dir: str = "runs"
) -> Path:
    """
    Run a single episode and write artifacts to run folder.

    Returns the path to the run folder.
    """
    # Create run folder
    run_path = create_run_folder(task_id, seed, output_dir)

    # Create environment
    env = create_scenario(task_config, seed)

    # Create tool router
    router = ToolRouter()
    env_tools = create_env_tools(env)
    human_tools = create_human_tools(simulate=True)
    memory_tools, memory_store = create_memory_tools()

    for name, handler in {**env_tools, **human_tools, **memory_tools}.items():
        router.register(name, handler)

    # Create logger
    logger = EventLogger(
        run_id=run_path.name,
        task_id=task_id,
        seed=seed,
        run_path=run_path,
        prompt_version=prompt_version,
        model="scripted"
    )

    # Create agent
    agent = ScriptedAgent(task_config)
    config = AgentConfig(prompt_version=prompt_version)

    # Run agent loop
    try:
        agent_outcome, final_answer = run_agent_loop(
            agent=agent,
            env=env,
            router=router,
            logger=logger,
            task_config=task_config,
            config=config
        )
    finally:
        logger.close()

    # Get final pose from environment (authoritative)
    final_pose = {"x": env.robot_pose.x, "y": env.robot_pose.y}

    # Load events
    events = load_events(run_path)

    # === CRITICAL: Evaluate actual success based on criteria ===
    if agent_outcome == "completed":
        # Agent claims to be done - verify against success criteria
        eval_result = evaluate_success(
            task_config=task_config,
            final_pose=final_pose,
            events=events,
            final_answer=final_answer or ""
        )
        outcome = "success" if eval_result.success else "failure"
        partial_score = eval_result.partial_score
        outcome_reason = eval_result.reason
    elif agent_outcome == "timeout":
        outcome = "timeout"
        partial_score = 0.0
        outcome_reason = "Max steps reached"
    elif agent_outcome == "abort":
        outcome = "abort"
        partial_score = 0.0
        outcome_reason = "Too many consecutive failures"
    else:
        outcome = agent_outcome
        partial_score = 0.0
        outcome_reason = "Unknown outcome"

    # Compute metrics using centralized function
    metrics = compute_episode_metrics(events, task_config, outcome)

    # Override with evaluated values
    metrics["success"] = outcome == "success"
    metrics["partial_score"] = partial_score
    metrics["outcome"] = outcome
    metrics["outcome_reason"] = outcome_reason

    # Add run metadata
    metrics["task_id"] = task_id
    metrics["seed"] = seed
    metrics["prompt_version"] = prompt_version
    metrics["final_pose"] = final_pose

    # Write metrics
    metrics_path = run_path / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Write final answer
    final_answer_path = run_path / "final_answer.txt"
    with open(final_answer_path, "w") as f:
        f.write(final_answer or "No final answer provided.\n")

    # Create frames directory
    frames_path = run_path / "frames"
    frames_path.mkdir(exist_ok=True)

    return run_path


def load_task_config(task_spec: str) -> tuple[str, dict]:
    """
    Load task configuration from YAML file.

    Args:
        task_spec: Format "path/to/tasks.yaml:task_id" or just "path/to/tasks.yaml"

    Returns:
        (task_id, task_config dict)
    """
    if ":" in task_spec:
        yaml_path, task_id = task_spec.rsplit(":", 1)
    else:
        yaml_path = task_spec
        task_id = None

    with open(yaml_path, "r") as f:
        suite = yaml.safe_load(f)

    tasks = suite.get("tasks", [])

    if task_id:
        for t in tasks:
            if t.get("id") == task_id:
                return task_id, t
        raise ValueError(f"Task '{task_id}' not found in {yaml_path}")
    elif tasks:
        return tasks[0]["id"], tasks[0]
    else:
        raise ValueError(f"No tasks found in {yaml_path}")


def main():
    parser = argparse.ArgumentParser(description="Run a single evaluation episode")
    parser.add_argument(
        "--task",
        required=True,
        help="Task spec: path/to/tasks.yaml:task_id"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for scenario generation"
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
        help="Base directory for run outputs"
    )

    args = parser.parse_args()

    try:
        task_id, task_config = load_task_config(args.task)
    except FileNotFoundError:
        print(f"Error: Task file not found: {args.task}")
        return
    except Exception as e:
        print(f"Error loading task config: {e}")
        return

    print(f"Running episode: task={task_id}, seed={args.seed}, prompt={args.prompt}")

    run_path = run_episode(task_id, args.seed, args.prompt, task_config, args.output_dir)

    print(f"Run folder created: {run_path}")

    # Show summary
    metrics_path = run_path / "metrics.json"
    with open(metrics_path) as f:
        metrics = json.load(f)
    print(f"  Outcome: {metrics['outcome']}")
    print(f"  Reason: {metrics.get('outcome_reason', 'N/A')}")
    print(f"  Partial score: {metrics['partial_score']:.2f}")
    print(f"  Steps: {metrics['steps_total']}")
    print(f"  Tool calls: {metrics['tool_calls_total']}")
    print(f"  Evidence used: {metrics['evidence_used']}")


if __name__ == "__main__":
    main()
