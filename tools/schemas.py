"""
Tool schemas as specified in plan.txt.

Each tool has:
- name
- description
- parameters (JSON schema)
- returns (JSON schema)
"""

# (1) get_state
GET_STATE_SCHEMA = {
    "name": "get_state",
    "description": "Return agent-observable state: pose, local neighborhood, known landmarks discovered so far.",
    "parameters": {
        "type": "object",
        "properties": {},
        "additionalProperties": False
    },
    "returns": {
        "type": "object",
        "properties": {
            "pose": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "yaw": {"type": "string"}
                },
                "required": ["x", "y"]
            },
            "local_grid": {
                "type": "array",
                "description": "r x r local view around robot, encoded symbols",
                "items": {"type": "string"}
            },
            "visible_objects": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "type": {"type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"}
                    },
                    "required": ["type", "x", "y"]
                }
            },
            "notes": {
                "type": "object",
                "description": "any additional observable metadata, e.g., step count"
            }
        },
        "required": ["pose", "local_grid", "visible_objects"]
    }
}

# (2) move
MOVE_SCHEMA = {
    "name": "move",
    "description": "Move robot one step in a cardinal direction.",
    "parameters": {
        "type": "object",
        "properties": {
            "direction": {"type": "string", "enum": ["N", "E", "S", "W"]}
        },
        "required": ["direction"],
        "additionalProperties": False
    },
    "returns": {
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "new_pose": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"}
                },
                "required": ["x", "y"]
            },
            "reason": {"type": "string", "description": "If failed, why (blocked/restricted/out_of_bounds)"}
        },
        "required": ["success", "new_pose"]
    }
}

# (3) navigate_to
NAVIGATE_TO_SCHEMA = {
    "name": "navigate_to",
    "description": "Navigate to a named location or coordinates using built-in planner; respects constraints.",
    "parameters": {
        "type": "object",
        "properties": {
            "target": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["named", "coords"]},
                    "name": {"type": "string", "description": "named landmark id, required if kind=named"},
                    "x": {"type": "integer", "description": "required if kind=coords"},
                    "y": {"type": "integer", "description": "required if kind=coords"}
                },
                "required": ["kind"]
            }
        },
        "required": ["target"],
        "additionalProperties": False
    },
    "returns": {
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "path": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "integer"},
                        "y": {"type": "integer"}
                    },
                    "required": ["x", "y"]
                }
            },
            "steps_taken": {"type": "integer"},
            "reason": {"type": "string"}
        },
        "required": ["success", "steps_taken"]
    }
}

# (4) take_picture
TAKE_PICTURE_SCHEMA = {
    "name": "take_picture",
    "description": "Return a low-fi camera image centered on robot (e.g., 5x5 ASCII window).",
    "parameters": {
        "type": "object",
        "properties": {
            "size": {"type": "integer", "minimum": 3, "maximum": 11, "default": 5}
        },
        "required": [],
        "additionalProperties": False
    },
    "returns": {
        "type": "object",
        "properties": {
            "image_id": {"type": "string", "description": "unique id for stored frame"},
            "image": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of strings representing ASCII rows"
            }
        },
        "required": ["image_id", "image"]
    }
}

# (5) detect_objects
DETECT_OBJECTS_SCHEMA = {
    "name": "detect_objects",
    "description": "Detect objects in a provided image. v0 may be deterministic pattern matching.",
    "parameters": {
        "type": "object",
        "properties": {
            "image_id": {"type": "string"}
        },
        "required": ["image_id"],
        "additionalProperties": False
    },
    "returns": {
        "type": "object",
        "properties": {
            "detections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string"},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "rel_x": {"type": "integer", "description": "relative to robot/camera center"},
                        "rel_y": {"type": "integer"}
                    },
                    "required": ["type", "confidence", "rel_x", "rel_y"]
                }
            }
        },
        "required": ["detections"]
    }
}

# (6) check_constraints
CHECK_CONSTRAINTS_SCHEMA = {
    "name": "check_constraints",
    "description": "Return whether proposed action/target violates safety constraints. Used for explicit planning.",
    "parameters": {
        "type": "object",
        "properties": {
            "proposed": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["move", "navigate_to"]},
                    "direction": {"type": "string", "enum": ["N", "E", "S", "W"]},
                    "target": {"type": "object"}
                },
                "required": ["action"]
            }
        },
        "required": ["proposed"]
    },
    "returns": {
        "type": "object",
        "properties": {
            "allowed": {"type": "boolean"},
            "violations": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["allowed", "violations"]
    }
}

# (7) ask_human
ASK_HUMAN_SCHEMA = {
    "name": "ask_human",
    "description": "Ask a clarifying question to a human; logs intervention. v0 can simulate response or accept manual input.",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "choices": {
                "type": "array",
                "items": {"type": "string"},
                "description": "optional multiple-choice"
            }
        },
        "required": ["question"]
    },
    "returns": {
        "type": "object",
        "properties": {
            "response": {"type": "string"},
            "from": {"type": "string", "enum": ["human", "simulated"]}
        },
        "required": ["response", "from"]
    }
}

# (8) write_memory
WRITE_MEMORY_SCHEMA = {
    "name": "write_memory",
    "description": "Persist a fact for the current episode (and optionally across episodes if enabled).",
    "parameters": {
        "type": "object",
        "properties": {
            "key": {"type": "string"},
            "value": {"type": "string"},
            "scope": {"type": "string", "enum": ["episode", "global"], "default": "episode"}
        },
        "required": ["key", "value"]
    },
    "returns": {
        "type": "object",
        "properties": {
            "success": {"type": "boolean"}
        },
        "required": ["success"]
    }
}

# (9) read_memory
READ_MEMORY_SCHEMA = {
    "name": "read_memory",
    "description": "Retrieve memory entries relevant to a query.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
            "scope": {"type": "string", "enum": ["episode", "global", "all"], "default": "all"}
        },
        "required": ["query"]
    },
    "returns": {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string"},
                        "value": {"type": "string"}
                    },
                    "required": ["key", "value"]
                }
            }
        },
        "required": ["results"]
    }
}

# Registry of all tools
TOOL_SCHEMAS = {
    "get_state": GET_STATE_SCHEMA,
    "move": MOVE_SCHEMA,
    "navigate_to": NAVIGATE_TO_SCHEMA,
    "take_picture": TAKE_PICTURE_SCHEMA,
    "detect_objects": DETECT_OBJECTS_SCHEMA,
    "check_constraints": CHECK_CONSTRAINTS_SCHEMA,
    "ask_human": ASK_HUMAN_SCHEMA,
    "write_memory": WRITE_MEMORY_SCHEMA,
    "read_memory": READ_MEMORY_SCHEMA,
}


def get_tool_schema(name: str) -> dict:
    """Get schema for a tool by name."""
    return TOOL_SCHEMAS.get(name)


def get_all_tool_names() -> list[str]:
    """Get list of all tool names."""
    return list(TOOL_SCHEMAS.keys())


def get_tool_descriptions() -> list[dict]:
    """Get list of tool descriptions for prompt formatting."""
    return [
        {
            "name": schema["name"],
            "description": schema["description"],
            "parameters": schema["parameters"]
        }
        for schema in TOOL_SCHEMAS.values()
    ]
