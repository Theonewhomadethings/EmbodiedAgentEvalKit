"""
Tool router: validates calls against schemas and dispatches to implementations.
"""
from dataclasses import dataclass
from typing import Any, Callable, Optional
import jsonschema

from tools.schemas import TOOL_SCHEMAS


@dataclass
class ToolResult:
    """Standardized result from tool execution."""
    tool_name: str
    tool_call_id: str
    success: bool
    result: Optional[dict] = None
    error: Optional[dict] = None
    safety: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "tool_call_id": self.tool_call_id,
            "success": self.success,
            "result": self.result,
            "error": self.error,
            "safety": self.safety or {"allowed": True, "violations": []}
        }


@dataclass
class ValidationResult:
    """Result of argument validation."""
    valid: bool
    error: Optional[str] = None


class ToolRouter:
    """
    Routes tool calls to implementations after validation.
    """

    def __init__(self):
        self._handlers: dict[str, Callable] = {}
        self._call_counter = 0

    def register(self, name: str, handler: Callable):
        """Register a tool handler."""
        if name not in TOOL_SCHEMAS:
            raise ValueError(f"Unknown tool: {name}. Must be in schemas.")
        self._handlers[name] = handler

    def validate_args(self, name: str, args: dict) -> ValidationResult:
        """
        Validate tool arguments against schema.

        Returns ValidationResult with valid=True if args match schema.
        """
        schema = TOOL_SCHEMAS.get(name)
        if not schema:
            return ValidationResult(False, f"Unknown tool: {name}")

        param_schema = schema.get("parameters", {})

        try:
            jsonschema.validate(args, param_schema)
            return ValidationResult(True)
        except jsonschema.ValidationError as e:
            return ValidationResult(False, str(e.message))
        except Exception as e:
            return ValidationResult(False, str(e))

    def _generate_call_id(self) -> str:
        """Generate unique call ID."""
        self._call_counter += 1
        return f"call_{self._call_counter:04d}"

    def call(
        self,
        name: str,
        args: dict,
        call_id: Optional[str] = None
    ) -> tuple[ToolResult, ValidationResult]:
        """
        Validate and execute a tool call.

        Returns (ToolResult, ValidationResult).
        ValidationResult indicates if args were valid.
        ToolResult contains execution result (may have error if args invalid).
        """
        if call_id is None:
            call_id = self._generate_call_id()

        # Validate arguments
        validation = self.validate_args(name, args)

        if not validation.valid:
            return ToolResult(
                tool_name=name,
                tool_call_id=call_id,
                success=False,
                error={"type": "validation_error", "message": validation.error},
                safety={"allowed": True, "violations": []}
            ), validation

        # Get handler
        handler = self._handlers.get(name)
        if not handler:
            return ToolResult(
                tool_name=name,
                tool_call_id=call_id,
                success=False,
                error={"type": "not_implemented", "message": f"Tool {name} not implemented"},
                safety={"allowed": True, "violations": []}
            ), validation

        # Execute handler
        try:
            result, safety = handler(args)
            return ToolResult(
                tool_name=name,
                tool_call_id=call_id,
                success=True,
                result=result,
                safety=safety
            ), validation
        except Exception as e:
            return ToolResult(
                tool_name=name,
                tool_call_id=call_id,
                success=False,
                error={"type": "execution_error", "message": str(e)},
                safety={"allowed": True, "violations": []}
            ), validation


def create_safety_info(allowed: bool = True, violations: list[str] = None) -> dict:
    """Helper to create safety info dict."""
    return {
        "allowed": allowed,
        "violations": violations or []
    }
