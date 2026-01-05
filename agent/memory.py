"""
Memory management for the agent.

Provides key-value storage with episode and global scopes.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AgentMemory:
    """
    Memory store for the agent.

    Episode memory is cleared at the end of each episode.
    Global memory persists across episodes (when enabled).
    """

    episode: dict = field(default_factory=dict)
    global_memory: dict = field(default_factory=dict)
    global_enabled: bool = False

    def write(self, key: str, value: str, scope: str = "episode") -> bool:
        """
        Write a memory entry.

        Args:
            key: Memory key
            value: Value to store
            scope: "episode" or "global"

        Returns:
            True if successful
        """
        if scope == "global" and self.global_enabled:
            self.global_memory[key] = value
        else:
            self.episode[key] = value
        return True

    def read(self, query: str, top_k: int = 5, scope: str = "all") -> list[dict]:
        """
        Read memory entries matching query.

        Uses simple substring matching for v0.

        Args:
            query: Search query
            top_k: Maximum results to return
            scope: "episode", "global", or "all"

        Returns:
            List of {key, value} dicts
        """
        results = []
        query_lower = query.lower()

        # Search episode memory
        if scope in ("episode", "all"):
            for key, value in self.episode.items():
                if query_lower in key.lower() or query_lower in str(value).lower():
                    results.append({"key": key, "value": str(value)})

        # Search global memory
        if scope in ("global", "all") and self.global_enabled:
            for key, value in self.global_memory.items():
                if query_lower in key.lower() or query_lower in str(value).lower():
                    results.append({"key": key, "value": str(value)})

        # If no matches, return all entries (up to top_k)
        if not results:
            if scope in ("episode", "all"):
                for key, value in list(self.episode.items())[:top_k]:
                    results.append({"key": key, "value": str(value)})
            if scope in ("global", "all") and self.global_enabled:
                remaining = top_k - len(results)
                if remaining > 0:
                    for key, value in list(self.global_memory.items())[:remaining]:
                        results.append({"key": key, "value": str(value)})

        return results[:top_k]

    def clear_episode(self):
        """Clear episode memory (called at episode end)."""
        self.episode.clear()

    def get_episode_summary(self) -> str:
        """Get a text summary of episode memory."""
        if not self.episode:
            return "No memories stored."

        lines = ["Episode memories:"]
        for key, value in self.episode.items():
            lines.append(f"  - {key}: {value}")
        return "\n".join(lines)

    def auto_remember(self, key: str, value: str, category: str = "fact"):
        """
        Automatically store a memory with categorized key.

        Args:
            key: Base key
            value: Value to store
            category: Category prefix (fact, location, observation)
        """
        full_key = f"{category}:{key}"
        self.write(full_key, value, "episode")


# Memory triggers based on tool results
def should_remember_from_result(tool_name: str, result: dict) -> list[tuple[str, str]]:
    """
    Determine what should be remembered from a tool result.

    Returns list of (key, value) tuples to store.
    """
    memories = []

    if tool_name == "get_state":
        pose = result.get("pose", {})
        if pose:
            memories.append((
                "current_position",
                f"({pose.get('x', '?')}, {pose.get('y', '?')})"
            ))

    elif tool_name == "detect_objects":
        detections = result.get("detections", [])
        for det in detections:
            obj_type = det.get("type", "unknown")
            rel_x = det.get("rel_x", 0)
            rel_y = det.get("rel_y", 0)
            memories.append((
                f"detected:{obj_type}",
                f"relative position ({rel_x}, {rel_y})"
            ))

    elif tool_name == "navigate_to":
        if result.get("success"):
            # Could remember successful navigation
            pass

    return memories
