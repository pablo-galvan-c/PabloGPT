"""
Memory recording tool for the agentic chatbot.

This tool allows Claude to store relevant information about the user
that will be included in future conversations for better context.
"""

import sys
import os
from typing import Any
from agent_types import ToolResult

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.user_memory import UserMemory

name = "record_memory"
description = "Record important information about the user to their persistent memory file. Use this when the user shares relevant details about their role, activities, committees, etc."
input_schema = {
    "type": "object",
    "properties": {
        "memory": {
            "type": "string",
            "description": "The information to remember about the user (e.g., 'Member of the Activities Committee', 'Organized the Welcome Week event', 'Nickname is Pablo')"
        },
        "category": {
            "type": "string",
            "enum": ["Role", "Status", "Committees", "Activities", "Expertise", "Other"],
            "description": "The category this memory belongs to (default: 'Other')",
            "default": "Other"
        }
    },
    "required": ["memory"]
}


def execute(args: dict[str, Any]) -> ToolResult:
    """
    Execute the memory recording tool.
    
    Args:
        args: Dictionary with 'memory' and optional 'category'
        
    Returns:
        ToolResult with success message
    """
    memory = args.get("memory", "").strip()
    category = args.get("category", "Other").strip()
    
    if not memory:
        return ToolResult(
            content="Error: Memory text cannot be empty"
        )
    
    if len(memory) > 500:
        return ToolResult(
            content="Error: Memory text is too long (max 500 characters)"
        )
    
    try:
        # Initialize memory system
        UserMemory.initialize()
        
        # Check if memory already exists
        if UserMemory.memory_exists(memory):
            return ToolResult(
                content=f"Memory already exists: '{memory}'"
            )
        
        # Add the memory
        success = UserMemory.add_memory(memory, category)
        
        if success:
            return ToolResult(
                content=f"✓ Recorded memory: '{memory}' (Category: {category})"
            )
        else:
            return ToolResult(
                content=f"Could not record memory (may be duplicate or invalid)"
            )
    
    except Exception as e:
        return ToolResult(
            content=f"Error recording memory: {str(e)}"
        )
