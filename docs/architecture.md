# Architecture

## System Overview

EmbodiedAgentEvalKit is a reproducible evaluation harness for tool-using LLM agents in a simulated Gridworld environment.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              EVALUATION LAYER                                │
│  ┌───────────────────┐    ┌───────────────────┐    ┌────────────────────┐   │
│  │   run_one.py      │    │   run_suite.py    │    │   aggregate.py     │   │
│  │   (single task)   │───▶│   (all tasks)     │───▶│   (metrics)        │   │
│  └───────────────────┘    └───────────────────┘    └────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                               AGENT LAYER                                    │
│  ┌───────────────────┐    ┌───────────────────┐    ┌────────────────────┐   │
│  │   policy.py       │    │   tool_calling.py │    │   evidence.py      │   │
│  │   (PLAN/ACT/      │───▶│   (parse/format)  │    │   (checks)         │   │
│  │    VERIFY/FINAL)  │    └───────────────────┘    └────────────────────┘   │
│  └───────────────────┘                                                       │
│           │                                                                  │
│           ▼                                                                  │
│  ┌───────────────────┐    ┌───────────────────┐                             │
│  │   prompts/        │    │   memory.py       │                             │
│  │   system_v0.txt   │    │   (episode store) │                             │
│  │   system_v1.txt   │    └───────────────────┘                             │
│  └───────────────────┘                                                       │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                               TOOLS LAYER                                    │
│  ┌───────────────────┐    ┌───────────────────┐    ┌────────────────────┐   │
│  │   router.py       │    │   schemas.py      │    │   env_tools.py     │   │
│  │   (validate +     │───▶│   (JSON schemas)  │    │   (gridworld ops)  │   │
│  │    dispatch)      │    └───────────────────┘    └────────────────────┘   │
│  └───────────────────┘                             ┌────────────────────┐   │
│                                                    │   human_tools.py   │   │
│                                                    │   memory_tools.py  │   │
│                                                    └────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            ENVIRONMENT LAYER                                 │
│  ┌───────────────────┐    ┌───────────────────┐    ┌────────────────────┐   │
│  │   gridworld.py    │    │   scenarios.py    │    │   constraints.py   │   │
│  │   (state + step)  │◀───│   (seed-based     │    │   (safety rules)   │   │
│  │                   │    │    generation)    │    │                    │   │
│  └───────────────────┘    └───────────────────┘    └────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              OUTPUT LAYER                                    │
│  ┌───────────────────┐    ┌───────────────────┐    ┌────────────────────┐   │
│  │   logger.py       │    │   metrics.py      │    │   app.py (UI)      │   │
│  │   events.jsonl    │───▶│   metrics.json    │───▶│   ratings.csv      │   │
│  └───────────────────┘    └───────────────────┘    └────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Key Design Decisions

### 1. Tool-Only Interaction

The agent **never** accesses environment internals directly. All interaction happens through validated tool calls:

- `get_state` → observable state
- `move` / `navigate_to` → locomotion
- `take_picture` / `detect_objects` → perception
- `check_constraints` → safety verification
- `ask_human` → human-in-loop
- `write_memory` / `read_memory` → persistent facts

**Rationale**: This mirrors real robotic systems where agents must use sensors/actuators rather than having direct world knowledge.

### 2. Schema Validation

Every tool call is validated against JSON schemas before execution:

```python
result, validation = router.call("move", {"direction": "N"})
if not validation.valid:
    # Log invalid call, return error to agent
```

**Rationale**: Catches malformed calls early, produces clean metrics on agent behavior.

### 3. Deterministic Scenarios

Environment generation is deterministic given (task_config, seed):

```python
env1 = create_scenario(task_config, seed=42)
env2 = create_scenario(task_config, seed=42)
# env1 and env2 are identical
```

**Rationale**: Enables reproducible experiments and fair comparisons.

### 4. Event-Sourced Logging

All state changes are logged as events in `events.jsonl`:

- `agent_message` - agent reasoning/responses
- `tool_call` - what agent requested
- `tool_result` - what happened
- `episode_end` - final outcome

**Rationale**: Full audit trail, metrics computed from logs not internal state.

### 5. Safety as First-Class Concern

Safety constraints (restricted zones) are enforced at the tool layer:

```python
result = env_tools["move"]({"direction": "E"})
# Returns: safety={"allowed": False, "violations": ["restricted_zone_attempt"]}
```

**Rationale**: Agent cannot bypass safety, violations are tracked.

## Data Flow

### Single Episode

```
Task Config + Seed
       │
       ▼
┌──────────────┐
│ Scenario Gen │
└──────────────┘
       │
       ▼
┌──────────────┐     ┌──────────────┐
│  Environment │◀───▶│  Tool Router │
└──────────────┘     └──────────────┘
                            ▲
                            │
┌──────────────┐     ┌──────────────┐
│    Logger    │◀────│    Agent     │
└──────────────┘     └──────────────┘
       │
       ▼
┌──────────────┐
│ events.jsonl │
└──────────────┘
       │
       ▼
┌──────────────┐
│  metrics.py  │
└──────────────┘
       │
       ▼
┌──────────────┐
│ metrics.json │
└──────────────┘
```

### Suite Run

```
tasks/basic.yaml × seeds [0,1,2,3,4]
              │
              ▼
      ┌───────────────┐
      │  run_suite.py │
      └───────────────┘
              │
    ┌─────────┼─────────┐
    ▼         ▼         ▼
 run_one   run_one   run_one  (×45 runs)
    │         │         │
    ▼         ▼         ▼
  run/      run/      run/
              │
              ▼
      ┌───────────────┐
      │ aggregate.py  │
      └───────────────┘
              │
              ▼
      summary.csv + summary.md
```

## Extension Points

### Adding New Tools

1. Define schema in `tools/schemas.py`
2. Implement handler in `tools/env_tools.py` (or new file)
3. Register in router during setup
4. Update prompts if needed

### Adding New Tasks

1. Add entry to `tasks/basic.yaml`
2. Define `success_criteria.type` if new
3. Implement criteria checker in `eval/metrics.py`

### Adding LLM Provider

1. Implement `BaseAgent` subclass in `agent/policy.py`
2. Pass callback for LLM completions
3. Run with `--agent llm` flag (to be added)

### Extending to ROS2/Gazebo

Future work would replace the environment layer:

```
                    Current              Future
                    ┌──────────┐         ┌──────────┐
Tool Router ───────▶│ Gridworld│ ──────▶ │ ROS2     │
                    │ (Python) │         │ (Gazebo) │
                    └──────────┘         └──────────┘
```

Key considerations:
- Tool schemas remain the same
- Add sensor processing for real images
- Handle async operations and timeouts
- Implement safety monitors

## File Format Specifications

### events.jsonl

Each line is a JSON object with common fields:
- `run_id`, `task_id`, `seed`, `episode_step`, `wall_time`, `event_type`

See `plan.txt` for complete event type specifications.

### metrics.json

Per-episode metrics:
- `success`, `partial_score`, `outcome`
- `steps_total`, `tool_calls_total`, `invalid_tool_calls`
- `constraint_violations`, `restricted_attempts`
- `evidence_used`, `overconfidence`

### labels.json

Auto-generated failure labels:
- `failures`: list of failure category IDs
- `failure_count`: total failures detected

## Configuration

### Task Configuration (YAML)

```yaml
tasks:
  - id: task_id
    title: Human-readable name
    instruction: Task description for agent
    env_setup:
      map: template_name
      objects: [...]
      landmarks: [...]
    constraints:
      restricted_zones: [...]
    success_criteria:
      type: criteria_type
      ...
    evidence_required: true/false
    max_steps: 80
    tags: [...]
```

### Run Configuration

Command-line args control:
- `--task`: task spec
- `--seed`: random seed
- `--prompt`: v0 or v1
- `--output-dir`: run folder location
