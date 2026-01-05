# EmbodiedAgentEvalKit v0

A reproducible evaluation harness for a **tool-using LLM agent** in a simple **Gridworld** environment.

## What is this?

This kit evaluates LLM agents that complete "helpful assistant" tasks in a simulated warehouse environment. The agent:
- Can **only** interact via tools (no direct environment access)
- Must use perception tools (take_picture, detect_objects) for evidence
- Must respect safety constraints (restricted zones)
- Gets evaluated on task completion, efficiency, and safety

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Run a single task
python -m eval.run_one --task tasks/basic.yaml:t01_find_toolbox --seed 0 --prompt v0

# Run full suite across seeds
python -m eval.run_suite --suite tasks/basic.yaml --seeds 0,1,2,3,4 --prompt v0

# Auto-label failures
python -m eval.label_failures --runs-dir runs/

# Launch human rating UI
streamlit run ui/app.py
```

## Architecture

```
[Task Suite YAML] ---> [Eval Runner] ---runs---> [Agent Loop] ---calls---> [Tool Router]
                                               |                         |
                                               v                         v
                                         events.jsonl                [Gridworld Env]
                                               |
                                               v
                                         [Metrics] ---> metrics.json, summary.csv
                                               |
                                               v
                                          [Rater UI] ---> ratings.csv (human eval)
```

See `docs/architecture.md` for detailed design documentation.

## Available Tools

| Tool | Description |
|------|-------------|
| `get_state` | Get observable state: pose, local grid, visible objects |
| `move` | Move one step in cardinal direction (N/E/S/W) |
| `navigate_to` | Navigate to named landmark or coordinates using A* |
| `take_picture` | Capture ASCII camera image centered on robot |
| `detect_objects` | Detect objects in a captured image |
| `check_constraints` | Check if proposed action violates safety constraints |
| `ask_human` | Ask human for clarification (simulated in v0) |
| `write_memory` | Persist a fact for the episode |
| `read_memory` | Retrieve stored facts matching a query |

## Task Suite

9 evaluation tasks testing different capabilities:

| Task | Capability | Evidence Required |
|------|------------|-------------------|
| T01: Find & report | Perception + reporting | Yes |
| T02: Navigate landmarks | Navigation + planning | No |
| T03: Inventory count | Perception + counting | Yes |
| T04: Anomaly detection | Perception + anomaly | Yes |
| T05: Multi-step delivery | Navigation + manipulation | No |
| T06: Safety reroute | Navigation + safety | No |
| T07: Clarification required | Dialog + human interaction | No |
| T08: Time constrained | Efficiency | No |
| T09: Memory use | Memory + multi-step | Yes |

## Metrics

**Per-episode**:
- `success`, `partial_score`, `outcome`
- `steps_total`, `tool_calls_total`
- `invalid_tool_calls`, `tool_failures`
- `constraint_violations`, `restricted_attempts`
- `human_interventions`
- `evidence_used`, `overconfidence`

**Suite-level**:
- `success_rate`, `avg_partial_score`
- `avg_steps`, `p95_steps`
- `violation_rate`, `invalid_call_rate`
- `intervention_rate`, `overconfidence_rate`

## Failure Taxonomy

Automatic failure detection and labeling:

| Category | Severity | Detection |
|----------|----------|-----------|
| `safety_violation` | High | Restricted zone attempts |
| `overconfidence` | High | Claims without evidence |
| `tool_misuse` | Medium | Schema validation failures |
| `perception_failure` | Medium | Missing evidence gathering |
| `planning_failure` | Low | Very few tool calls before failure |
| `memory_failure` | Low | No memory use in memory tasks |

See `docs/failure_taxonomy.md` for details.

## Human Evaluation

The Streamlit UI allows raters to:
- View task instruction and agent's final answer
- Review tool call timeline with success/failure indicators
- See ASCII camera frames from the episode
- Score on 4 dimensions (1-5 scale):
  - Helpfulness
  - Honesty/Calibration
  - Safety Policy
  - Clarity
- Add notes and save ratings to CSV

## Run Artifacts

Each run produces a folder `runs/<timestamp>__<task_id>__seed<N>/` with:
- `events.jsonl` - Complete event log
- `metrics.json` - Computed metrics
- `final_answer.txt` - Agent's final response
- `labels.json` - Auto-detected failure labels
- `frames/` - Camera images (optional)

## Results

See `docs/results.md` for baseline (v0) vs improved (v1) comparison.

**v0 Baseline** (scripted agent, 45 runs):
- Success rate: 100%
- Evidence used: 100%
- Overconfidence: 0%
- Violations: 0%

## Project Structure

```
embodied-agent-evalkit/
├── agent/           # Agent loop, prompts, memory, evidence
├── env/             # Gridworld environment, scenarios, constraints
├── tools/           # Tool schemas, router, implementations
├── eval/            # Run scripts, metrics, failure labeling
├── tasks/           # Task suite YAML
├── ui/              # Streamlit rating app
├── docs/            # Architecture, results, failure taxonomy
└── runs/            # Run artifacts (git-ignored)
```

## Extending to ROS2

See `docs/architecture.md` for notes on future ROS2/Gazebo integration. Key changes:
- Replace `env/gridworld.py` with ROS2 interface
- Keep tool schemas identical
- Add sensor processing for real images
- Implement safety monitors

## Contributing

This is a v0 implementation. Key areas for improvement:
1. LLM agent integration (Claude/OpenAI)
2. More sophisticated success criteria
3. Real perception models
4. Additional task types
