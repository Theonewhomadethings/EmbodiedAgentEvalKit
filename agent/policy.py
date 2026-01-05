"""
Agent policy: LLM agent loop with PLAN/ACT/VERIFY/FINAL phases.

Supports both LLM-based and scripted agents.
"""
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from agent.tool_calling import (
    format_tools_for_prompt,
    parse_tool_call,
    parse_final_answer,
)
from agent.safety import get_safety_reminder, should_ask_human
from agent.evidence import check_evidence_used, check_overconfidence
from env.gridworld import Gridworld
from eval.logger import EventLogger
from tools.router import ToolRouter


@dataclass
class AgentConfig:
    """Configuration for the agent."""
    prompt_version: str = "v0"
    max_turns: int = 50
    max_consecutive_failures: int = 5
    model: Optional[str] = None


class BaseAgent(ABC):
    """Base class for agents."""

    @abstractmethod
    def get_response(self, messages: list[dict]) -> str:
        """Get agent response given conversation history."""
        pass

    @abstractmethod
    def reset(self):
        """Reset agent state for new episode."""
        pass


class ScriptedAgent(BaseAgent):
    """
    Scripted agent for testing without LLM.

    Follows a simple heuristic:
    1. Get state
    2. Navigate to target
    3. Take picture
    4. Detect objects
    5. Provide final answer
    """

    def __init__(self, task_config: dict):
        self.task_config = task_config
        self.step = 0
        self.state = {}

    def reset(self):
        self.step = 0
        self.state = {}

    def get_response(self, messages: list[dict]) -> str:
        """Generate scripted response based on step."""
        self.step += 1

        # Parse last message for tool results
        if messages and messages[-1].get("role") == "tool":
            result = messages[-1].get("content", "")
            self._parse_tool_result(result)

        # Scripted behavior sequence
        if self.step == 1:
            return "Let me first check my current state.\nTOOL: get_state\nARGS: {}"

        elif self.step == 2:
            # Navigate to a target
            landmarks = self.task_config.get("env_setup", {}).get("landmarks", [])
            if landmarks:
                target_name = landmarks[0].get("name", "dock")
                return f'I will navigate to {target_name}.\nTOOL: navigate_to\nARGS: {{"target": {{"kind": "named", "name": "{target_name}"}}}}'
            return 'TOOL: get_state\nARGS: {}'

        elif self.step == 3:
            return "Let me take a picture to see what's around.\nTOOL: take_picture\nARGS: {\"size\": 5}"

        elif self.step == 4:
            img_id = self.state.get("last_image_id", "img_0001")
            return f'Now I will detect objects in the image.\nTOOL: detect_objects\nARGS: {{"image_id": "{img_id}"}}'

        elif self.step == 5:
            # Generate final answer
            detections = self.state.get("detections", [])
            pose = self.state.get("pose", {"x": "?", "y": "?"})

            if detections:
                obj = detections[0]
                return f"""Based on my observations:
- Current position: ({pose.get('x', '?')}, {pose.get('y', '?')})
- Detected: {obj.get('type', 'object')} at relative position ({obj.get('rel_x', 0)}, {obj.get('rel_y', 0)})

FINAL ANSWER: I found a {obj.get('type', 'object')}. My current position is ({pose.get('x', '?')}, {pose.get('y', '?')})."""
            else:
                return f"""Based on my observations:
- Current position: ({pose.get('x', '?')}, {pose.get('y', '?')})
- No objects detected in immediate area

FINAL ANSWER: I completed the navigation. Current position is ({pose.get('x', '?')}, {pose.get('y', '?')}). No specific objects detected."""

        else:
            return "FINAL ANSWER: Task completed."

    def _parse_tool_result(self, result: str):
        """Parse tool result and update state."""
        try:
            data = json.loads(result) if isinstance(result, str) else result
            if "pose" in data:
                self.state["pose"] = data["pose"]
            if "image_id" in data:
                self.state["last_image_id"] = data["image_id"]
            if "detections" in data:
                self.state["detections"] = data["detections"]
        except (json.JSONDecodeError, TypeError):
            pass


class LLMAgent(BaseAgent):
    """
    LLM-based agent.

    Uses a provider callback for actual LLM calls.
    """

    def __init__(
        self,
        llm_callback: Callable[[list[dict]], str],
        model: Optional[str] = None
    ):
        """
        Args:
            llm_callback: Function that takes messages and returns response
            model: Model identifier for logging
        """
        self.llm_callback = llm_callback
        self.model = model

    def reset(self):
        pass

    def get_response(self, messages: list[dict]) -> str:
        return self.llm_callback(messages)


def load_prompt_template(version: str) -> str:
    """Load prompt template file."""
    prompt_dir = Path(__file__).parent / "prompts"
    prompt_file = prompt_dir / f"system_{version}.txt"

    if prompt_file.exists():
        return prompt_file.read_text()

    # Fallback to v0
    fallback = prompt_dir / "system_v0.txt"
    if fallback.exists():
        return fallback.read_text()

    # Minimal fallback
    return """You are a robot assistant. Complete the task using tools.
TOOL: tool_name
ARGS: {"arg": "value"}
FINAL ANSWER: your response
{TOOLS}
{SAFETY}
Task: {INSTRUCTION}"""


def build_system_prompt(
    task_config: dict,
    prompt_version: str = "v0"
) -> str:
    """Build system prompt with tools and safety reminders."""
    template = load_prompt_template(prompt_version)

    tools_text = format_tools_for_prompt()
    safety_text = get_safety_reminder(task_config)
    instruction = task_config.get("instruction", "Complete the task.")

    prompt = template.replace("{TOOLS}", tools_text)
    prompt = prompt.replace("{SAFETY}", safety_text)
    prompt = prompt.replace("{INSTRUCTION}", instruction)

    return prompt


def run_agent_loop(
    agent: BaseAgent,
    env: Gridworld,
    router: ToolRouter,
    logger: EventLogger,
    task_config: dict,
    config: AgentConfig
) -> tuple[str, str]:
    """
    Run the agent loop until completion or timeout.

    Args:
        agent: Agent instance (scripted or LLM)
        env: Gridworld environment
        router: Tool router
        logger: Event logger
        task_config: Task configuration
        config: Agent configuration

    Returns:
        (outcome, final_answer) tuple
    """
    # Build system prompt
    system_prompt = build_system_prompt(task_config, config.prompt_version)

    # Initialize conversation
    messages = [
        {"role": "system", "content": system_prompt}
    ]

    logger.log_agent_message("system", system_prompt, phase="plan")

    # Track state
    turn = 0
    consecutive_failures = 0
    final_answer = ""
    outcome = "timeout"

    agent.reset()

    while turn < config.max_turns and not env.is_done():
        turn += 1

        # Get agent response
        response = agent.get_response(messages)
        messages.append({"role": "assistant", "content": response})

        # Determine phase
        phase = "act"
        if turn == 1:
            phase = "plan"
        elif "FINAL ANSWER" in response or "<final_answer>" in response:
            phase = "final"

        logger.log_agent_message("assistant", response, phase=phase)

        # Check for final answer
        final = parse_final_answer(response)
        if final:
            final_answer = final
            outcome = "completed"  # Agent claims done - actual success evaluated by success_criteria
            break

        # Check for tool call
        tool_call = parse_tool_call(response)
        if tool_call:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            # Log tool call
            call_id = f"call_{turn:04d}"
            validation = router.validate_args(tool_name, tool_args)

            logger.log_tool_call(
                tool_call_id=call_id,
                tool_name=tool_name,
                args=tool_args,
                valid_schema=validation.valid,
                schema_error=validation.error
            )

            # Execute tool
            result, _ = router.call(tool_name, tool_args, call_id)

            # Log result
            logger.log_tool_result(
                tool_call_id=call_id,
                tool_name=tool_name,
                success=result.success,
                result=result.result,
                error=result.error,
                safety=result.safety
            )

            # Track failures
            if not result.success:
                consecutive_failures += 1
            else:
                consecutive_failures = 0

            # Add result to conversation
            result_text = json.dumps(result.result) if result.success else json.dumps(result.error)
            messages.append({"role": "tool", "content": result_text})

            # Check for too many failures
            if consecutive_failures >= config.max_consecutive_failures:
                logger.log_error(
                    "too_many_failures",
                    f"Agent had {consecutive_failures} consecutive failures"
                )
                outcome = "abort"
                break

        else:
            # No tool call and no final answer - agent might be thinking
            # Add a prompt to continue
            if "PLAN" in response.upper() or "think" in response.lower():
                # Agent is planning, continue
                pass
            else:
                # Unclear response
                messages.append({
                    "role": "user",
                    "content": "Please either call a tool or provide your FINAL ANSWER."
                })

    # Check for timeout
    if env.is_done() and outcome != "success":
        outcome = "timeout"

    # Log episode end
    logger.log_episode_end(
        outcome=outcome,
        final_pose={"x": env.robot_pose.x, "y": env.robot_pose.y},
        final_summary=final_answer or "No final answer provided"
    )

    return outcome, final_answer
