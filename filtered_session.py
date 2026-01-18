from typing import List, Dict, Any
from agents import SQLiteSession


class FilteredSession(SQLiteSession):
    """
    A wrapper around SQLiteSession that filters out tool call messages
    when providing conversation history to the API.
    
    Tool call messages (like image_generation_call, web_search_call, etc.)
    contain metadata that causes BadRequestError when sent to the API.
    This class filters them out while preserving user and assistant messages.
    """
    
    def __init__(self, session_id: str, db_path: str):
        """Initialize the filtered session."""
        super().__init__(session_id, db_path)
    
    async def get_items(self) -> List[Dict[str, Any]]:
        """
        Get conversation items with tool call messages filtered out.
        
        Returns only messages that should be included in API requests:
        - User messages (role: "user")
        - Assistant messages (role: "assistant", type: "message")
        
        Filters out:
        - Tool call messages (type ends with "_call")
        - Other internal agent messages
        """
        # Get all items from the parent class
        all_items = await super().get_items()
        
        # Filter items
        filtered_items = []
        for item in all_items:
            # Keep messages with "role" field (user/assistant messages)
            if "role" in item:
                filtered_items.append(item)
            # Skip messages with "type" ending in "_call" (tool calls)
            elif "type" in item and item["type"].endswith("_call"):
                continue
            # Keep other message types (like "message" type)
            elif "type" in item and item["type"] == "message":
                filtered_items.append(item)
        
        return filtered_items
    
    async def get_all_items(self) -> List[Dict[str, Any]]:
        """
        Get ALL conversation items including tool calls.
        
        Use this for UI display where you want to show tool call status.
        """
        return await super().get_items()
