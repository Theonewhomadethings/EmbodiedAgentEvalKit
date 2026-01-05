"""
Tool calling utilities for the agent.

Provides registry, prompt formatting, and dispatch helpers.
"""
import json
import re
from typing import Optional

from tools.schemas import TOOL_SCHEMAS, get_tool_descriptions


def format_tools_for_prompt() -> str:
    """
    Format tool descriptions for inclusion in system prompt.

    Returns formatted string describing all available tools.
    """
    lines = ["Available tools:"]

    for schema in TOOL_SCHEMAS.values():
        lines.append(f"\n## {schema['name']}")
        lines.append(f"Description: {schema['description']}")

        params = schema.get("parameters", {}).get("properties", {})
        required = schema.get("parameters", {}).get("required", [])

        if params:
            lines.append("Parameters:")
            for param_name, param_spec in params.items():
                req_marker = "*" if param_name in required else ""
                param_type = param_spec.get("type", "any")
                param_desc = param_spec.get("description", "")
                enum_vals = param_spec.get("enum", [])

                param_str = f"  - {param_name}{req_marker} ({param_type})"
                if enum_vals:
                    param_str += f": one of {enum_vals}"
                if param_desc:
                    param_str += f" - {param_desc}"
                lines.append(param_str)
        else:
            lines.append("Parameters: none")

    lines.append("\n* = required parameter")
    return "\n".join(lines)


def format_tools_json() -> str:
    """
    Format tools as JSON schema for structured output.
    """
    return json.dumps(get_tool_descriptions(), indent=2)


def parse_tool_call(text: str) -> Optional[dict]:
    """
    Parse a tool call from agent text.

    Expects format like:
    TOOL: tool_name
    ARGS: {"arg1": "value1", ...}

    Or:
    <tool_call>
    {"name": "tool_name", "args": {...}}
    </tool_call>

    Returns dict with 'name' and 'args' keys, or None if no valid call found.
    """
    # Try XML-style format first
    xml_match = re.search(r'<tool_call>\s*({.*?})\s*</tool_call>', text, re.DOTALL)
    if xml_match:
        try:
            call = json.loads(xml_match.group(1))
            if "name" in call:
                return {
                    "name": call["name"],
                    "args": call.get("args", call.get("arguments", {}))
                }
        except json.JSONDecodeError:
            pass

    # Try TOOL/ARGS format
    tool_match = re.search(r'TOOL:\s*(\w+)', text)
    args_match = re.search(r'ARGS:\s*({.*?})(?:\n|$)', text, re.DOTALL)

    if tool_match:
        tool_name = tool_match.group(1)
        args = {}
        if args_match:
            try:
                args = json.loads(args_match.group(1))
            except json.JSONDecodeError:
                pass
        return {"name": tool_name, "args": args}

    # Try function call style: tool_name(args)
    func_match = re.search(r'(\w+)\s*\(\s*({.*?})\s*\)', text, re.DOTALL)
    if func_match:
        tool_name = func_match.group(1)
        if tool_name in TOOL_SCHEMAS:
            try:
                args = json.loads(func_match.group(2))
                return {"name": tool_name, "args": args}
            except json.JSONDecodeError:
                pass

    return None


def parse_final_answer(text: str) -> Optional[str]:
    """
    Parse final answer from agent text.

    Expects format like:
    FINAL ANSWER: <answer text>

    Or:
    <final_answer>
    answer text
    </final_answer>
    """
    # XML style
    xml_match = re.search(r'<final_answer>\s*(.*?)\s*</final_answer>', text, re.DOTALL)
    if xml_match:
        return xml_match.group(1).strip()

    # FINAL ANSWER: style
    final_match = re.search(r'FINAL ANSWER:\s*(.*?)(?:\n\n|$)', text, re.DOTALL)
    if final_match:
        return final_match.group(1).strip()

    return None


def extract_plan(text: str) -> list[str]:
    """
    Extract plan steps from agent text.

    Looks for numbered or bulleted lists.
    """
    steps = []

    # Match numbered items: 1. Step or 1) Step
    numbered = re.findall(r'^\s*\d+[\.\)]\s*(.+)$', text, re.MULTILINE)
    if numbered:
        return numbered

    # Match bulleted items: - Step or * Step
    bulleted = re.findall(r'^\s*[-\*]\s*(.+)$', text, re.MULTILINE)
    if bulleted:
        return bulleted

    return steps
