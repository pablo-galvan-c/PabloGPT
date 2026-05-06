"""
Shared agent interface types used by the CLI and LLM modules.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional


class ToolCall:
    """Represents a tool call made by the agent."""

    def __init__(self, name: str, arguments: dict[str, Any], tool_use_id: Optional[str] = None):
        self.name = name
        self.arguments = arguments
        self.tool_use_id = tool_use_id

    def __repr__(self) -> str:
        return f"ToolCall(name={self.name}, arguments={self.arguments}, tool_use_id={self.tool_use_id})"


@dataclass
class ToolResult:
    """Result from a tool execution."""
    content: str  # The main result
    thinking: Optional[str] = None  # Optional planning/thinking message 


@dataclass
class AgentResponse:
    """Represents a response from the agent."""

    message: str
    tool_calls: list[ToolCall]
    thinking: Optional[str] = None


class Model(ABC):
    """Abstract base class for the language model."""

    @abstractmethod
    def generate(self, user_input: str, conversation_history: Optional[list[dict[str, Any]]] = None, continue_conversation: bool = False) -> AgentResponse:
        """Generate a response based on user input and conversation history."""
        pass


class ToolExecutor(ABC):
    """Abstract base class for executing tools."""

    @abstractmethod
    def execute(self, tool_call: ToolCall) -> str:
        """Execute a tool call and return the result."""
        pass
