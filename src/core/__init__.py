"""
Core package for the agentic chatbot.

This package contains the main agent orchestration and supporting modules.
"""

from .agent import Agent, AgentStep, ToolExecution
from .tool_manager import ToolManager
from .llm import (
    BedrockModel,
    create_claude_sonnet_4,
    create_claude_haiku_4,
    create_claude_3_5_sonnet,
    create_claude_3_5_haiku,
    check_bedrock_setup,
    get_example_tools,
)

__all__ = [
    'Agent',
    'AgentStep',
    'ToolExecution',
    'ToolManager',
    'BedrockModel',
    'create_claude_sonnet_4',
    'create_claude_haiku_4',
    'create_claude_3_5_sonnet',
    'create_claude_3_5_haiku',
    'check_bedrock_setup',
    'get_example_tools',
]