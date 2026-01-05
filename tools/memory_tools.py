"""
Memory tool implementations.

Provides episode-scoped and global memory storage.
"""
from typing import Optional

from tools.router import create_safety_info


class MemoryStore:
    """
    Simple key-value memory store with scoping.
    """

    def __init__(self):
        self.episode_memory: dict[str, str] = {}
        self.global_memory: dict[str, str] = {}

    def write(self, key: str, value: str, scope: str = "episode") -> bool:
        """Write a memory entry."""
        if scope == "episode":
            self.episode_memory[key] = value
        elif scope == "global":
            self.global_memory[key] = value
        else:
            self.episode_memory[key] = value
        return True

    def read(
        self,
        query: str,
        top_k: int = 5,
        scope: str = "all"
    ) -> list[dict]:
        """
        Read memory entries matching query.

        For v0, uses simple substring matching.
        """
        results = []

        # Determine which stores to search
        stores = []
        if scope in ("episode", "all"):
            stores.append(self.episode_memory)
        if scope in ("global", "all"):
            stores.append(self.global_memory)

        query_lower = query.lower()

        for store in stores:
            for key, value in store.items():
                # Simple matching: query in key or value
                if query_lower in key.lower() or query_lower in value.lower():
                    results.append({"key": key, "value": value})

        # If no matches, return all (up to top_k)
        if not results:
            for store in stores:
                for key, value in store.items():
                    results.append({"key": key, "value": value})
                    if len(results) >= top_k:
                        break
                if len(results) >= top_k:
                    break

        return results[:top_k]

    def clear_episode(self):
        """Clear episode memory (called at episode end)."""
        self.episode_memory.clear()

    def get_all_episode(self) -> dict[str, str]:
        """Get all episode memory."""
        return dict(self.episode_memory)

    def get_all_global(self) -> dict[str, str]:
        """Get all global memory."""
        return dict(self.global_memory)


def create_memory_tools(store: Optional[MemoryStore] = None) -> tuple[dict, MemoryStore]:
    """
    Create memory tool handlers.

    Args:
        store: Optional existing MemoryStore. Creates new one if None.

    Returns:
        Tuple of (tool handlers dict, MemoryStore instance)
    """
    if store is None:
        store = MemoryStore()

    def write_memory(args: dict) -> tuple[dict, dict]:
        """Write to memory."""
        key = args["key"]
        value = args["value"]
        scope = args.get("scope", "episode")

        success = store.write(key, value, scope)
        return {"success": success}, create_safety_info()

    def read_memory(args: dict) -> tuple[dict, dict]:
        """Read from memory."""
        query = args["query"]
        top_k = args.get("top_k", 5)
        scope = args.get("scope", "all")

        results = store.read(query, top_k, scope)
        return {"results": results}, create_safety_info()

    return {
        "write_memory": write_memory,
        "read_memory": read_memory,
    }, store
