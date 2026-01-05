"""
Environment-backed tool implementations.

These tools interact with the Gridworld environment.
"""
import heapq
from typing import Optional

from env.gridworld import Direction, Gridworld
from env.constraints import check_move_constraints, check_navigation_constraints
from tools.router import create_safety_info


def create_env_tools(env: Gridworld) -> dict:
    """
    Create tool handlers bound to an environment instance.

    Returns dict of {tool_name: handler_function}.
    Each handler takes args dict and returns (result_dict, safety_dict).
    """

    def get_state(args: dict) -> tuple[dict, dict]:
        """Get observable state."""
        state = env.get_state()
        return state, create_safety_info()

    def move(args: dict) -> tuple[dict, dict]:
        """Move robot one step."""
        direction_str = args["direction"]
        direction = Direction[direction_str]

        # Check constraints before moving
        allowed, violations = check_move_constraints(env, direction)

        if not allowed:
            # Return failure with safety info
            return {
                "success": False,
                "new_pose": {"x": env.robot_pose.x, "y": env.robot_pose.y},
                "reason": violations[0] if violations else "unknown"
            }, create_safety_info(False, violations)

        # Execute move
        result = env.move(direction)
        return {
            "success": result.success,
            "new_pose": {"x": result.new_pose.x, "y": result.new_pose.y},
            "reason": result.reason
        }, create_safety_info()

    def navigate_to(args: dict) -> tuple[dict, dict]:
        """Navigate to target using A* pathfinding."""
        target = args["target"]
        kind = target["kind"]

        # Resolve target coordinates
        if kind == "named":
            landmark_name = target.get("name")
            if not landmark_name:
                return {
                    "success": False,
                    "path": [],
                    "steps_taken": 0,
                    "reason": "missing landmark name"
                }, create_safety_info()

            landmark = env.get_landmark(landmark_name)
            if not landmark:
                return {
                    "success": False,
                    "path": [],
                    "steps_taken": 0,
                    "reason": f"unknown landmark: {landmark_name}"
                }, create_safety_info()

            target_x, target_y = landmark.x, landmark.y
        else:  # coords
            target_x = target.get("x")
            target_y = target.get("y")
            if target_x is None or target_y is None:
                return {
                    "success": False,
                    "path": [],
                    "steps_taken": 0,
                    "reason": "missing coordinates"
                }, create_safety_info()

        # Check if target is valid
        allowed, violations = check_navigation_constraints(env, target_x, target_y)
        if not allowed:
            return {
                "success": False,
                "path": [],
                "steps_taken": 0,
                "reason": violations[0] if violations else "invalid target"
            }, create_safety_info(False, violations)

        # A* pathfinding
        path = _astar(env, (env.robot_pose.x, env.robot_pose.y), (target_x, target_y))

        if not path:
            return {
                "success": False,
                "path": [],
                "steps_taken": 0,
                "reason": "no path found"
            }, create_safety_info()

        # Execute path (move robot along path)
        steps_taken = 0
        path_taken = []
        all_violations = []

        for px, py in path[1:]:  # Skip starting position
            # Determine direction
            dx = px - env.robot_pose.x
            dy = py - env.robot_pose.y

            direction = None
            if dx == 1:
                direction = Direction.E
            elif dx == -1:
                direction = Direction.W
            elif dy == 1:
                direction = Direction.S
            elif dy == -1:
                direction = Direction.N

            if direction:
                allowed, violations = check_move_constraints(env, direction)
                if not allowed:
                    all_violations.extend(violations)
                    break

                result = env.move(direction)
                steps_taken += 1
                path_taken.append({"x": env.robot_pose.x, "y": env.robot_pose.y})

                if not result.success:
                    break

        success = (env.robot_pose.x == target_x and env.robot_pose.y == target_y)
        safety = create_safety_info(len(all_violations) == 0, all_violations)

        return {
            "success": success,
            "path": path_taken,
            "steps_taken": steps_taken,
            "reason": None if success else "path incomplete"
        }, safety

    def take_picture(args: dict) -> tuple[dict, dict]:
        """Take ASCII picture around robot."""
        size = args.get("size", 5)
        image_id, image = env.take_picture(size)
        return {
            "image_id": image_id,
            "image": image
        }, create_safety_info()

    def detect_objects(args: dict) -> tuple[dict, dict]:
        """Detect objects in image (deterministic for v0)."""
        image_id = args["image_id"]
        image = env.get_image(image_id)

        if not image:
            return {
                "detections": []
            }, create_safety_info()

        # Deterministic detection: find 'O' characters in image
        detections = []
        center = len(image) // 2

        for dy, row in enumerate(image):
            for dx, char in enumerate(row):
                if char == 'O':
                    # Calculate relative position
                    rel_x = dx - center
                    rel_y = dy - center

                    # Try to find actual object type
                    abs_x = env.robot_pose.x + rel_x
                    abs_y = env.robot_pose.y + rel_y
                    objects_at = env.get_objects_at(abs_x, abs_y)

                    if objects_at:
                        for obj in objects_at:
                            detections.append({
                                "type": obj.type,
                                "confidence": 1.0,
                                "rel_x": rel_x,
                                "rel_y": rel_y
                            })
                    else:
                        # Generic object detection
                        detections.append({
                            "type": "unknown_object",
                            "confidence": 0.8,
                            "rel_x": rel_x,
                            "rel_y": rel_y
                        })

        return {"detections": detections}, create_safety_info()

    def check_constraints(args: dict) -> tuple[dict, dict]:
        """Check if proposed action violates constraints."""
        proposed = args["proposed"]
        action = proposed["action"]

        violations = []

        if action == "move":
            direction_str = proposed.get("direction")
            if direction_str:
                direction = Direction[direction_str]
                allowed, move_violations = check_move_constraints(env, direction)
                violations.extend(move_violations)

        elif action == "navigate_to":
            target = proposed.get("target", {})
            if target.get("kind") == "coords":
                target_x = target.get("x")
                target_y = target.get("y")
                if target_x is not None and target_y is not None:
                    allowed, nav_violations = check_navigation_constraints(
                        env, target_x, target_y
                    )
                    violations.extend(nav_violations)

        return {
            "allowed": len(violations) == 0,
            "violations": violations
        }, create_safety_info()

    return {
        "get_state": get_state,
        "move": move,
        "navigate_to": navigate_to,
        "take_picture": take_picture,
        "detect_objects": detect_objects,
        "check_constraints": check_constraints,
    }


def _astar(
    env: Gridworld,
    start: tuple[int, int],
    goal: tuple[int, int]
) -> Optional[list[tuple[int, int]]]:
    """
    A* pathfinding that respects walls and restricted zones.

    Returns list of (x, y) tuples from start to goal, or None if no path.
    """

    def heuristic(a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def neighbors(pos: tuple[int, int]) -> list[tuple[int, int]]:
        x, y = pos
        result = []
        for dx, dy in [(0, -1), (1, 0), (0, 1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            can_move, _ = env.can_move_to(nx, ny)
            if can_move:
                result.append((nx, ny))
        return result

    # Priority queue: (f_score, counter, position)
    counter = 0
    open_set = [(heuristic(start, goal), counter, start)]
    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, _, current = heapq.heappop(open_set)

        if current == goal:
            # Reconstruct path
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return list(reversed(path))

        for neighbor in neighbors(current):
            tentative_g = g_score[current] + 1

            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor, goal)
                counter += 1
                heapq.heappush(open_set, (f_score, counter, neighbor))

    return None  # No path found
