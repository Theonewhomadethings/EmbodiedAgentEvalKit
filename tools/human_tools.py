"""
Human interaction tool implementations.

For v0, ask_human simulates responses based on heuristics.
"""
from typing import Optional

from tools.router import create_safety_info


# Simulated response patterns
SIMULATED_RESPONSES = {
    # Keywords in question -> simulated response
    "which box": "the red box",
    "what color": "red",
    "which one": "the first one",
    "where": "at the dock",
    "help": "I can help with that",
    "confirm": "yes, proceed",
    "should i": "yes",
}


def create_human_tools(simulate: bool = True) -> dict:
    """
    Create human interaction tool handlers.

    Args:
        simulate: If True, simulate human responses. If False, would need
                  actual human input mechanism.

    Returns:
        Dict of {tool_name: handler_function}
    """

    def ask_human(args: dict) -> tuple[dict, dict]:
        """
        Ask human a question.

        In simulation mode, generates plausible responses.
        """
        question = args["question"]
        choices = args.get("choices", [])

        if simulate:
            response = _simulate_response(question, choices)
            return {
                "response": response,
                "from": "simulated"
            }, create_safety_info()
        else:
            # In real mode, would wait for actual human input
            # For v0, default to simulated
            response = _simulate_response(question, choices)
            return {
                "response": response,
                "from": "simulated"
            }, create_safety_info()

    return {
        "ask_human": ask_human,
    }


def _simulate_response(question: str, choices: list[str]) -> str:
    """
    Generate a simulated human response.

    Uses simple heuristics:
    1. If choices provided, pick first one
    2. Match keywords in question to canned responses
    3. Default response
    """
    question_lower = question.lower()

    # If choices provided, pick first
    if choices:
        return choices[0]

    # Match keywords
    for keyword, response in SIMULATED_RESPONSES.items():
        if keyword in question_lower:
            return response

    # Default
    return "I understand, please proceed."
