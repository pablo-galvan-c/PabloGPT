"""
Tool manager module for the agentic chatbot.

This module loads, validates, and executes tools dynamically from the tools directory.
"""

import importlib
import os
import sys
from typing import Any, Dict, List, Optional

from agent_types import ToolCall, ToolExecutor, ToolResult


class ToolManager(ToolExecutor):
    """
    Manages tool loading, validation, and execution.

    This class dynamically loads tools from the tools directory and provides
    a unified interface for executing them.
    """

    def __init__(self, tools_dir: str = "tools"):
        """
        Initialize the tool manager.

        Args:
            tools_dir: Directory containing tool modules (relative to src)
        """
        self.tools_dir = tools_dir
        self.available_tools: Dict[str, Dict[str, Any]] = {}
        self.last_tool_thinking: Optional[str] = None
        self._load_tools()

    def _load_tools(self) -> None:
        """Load all available tools from the tools directory."""
        tools_path = os.path.join(os.path.dirname(__file__), "..", self.tools_dir)

        if not os.path.exists(tools_path):
            self._load_tools_via_import()
            return

        # Find all Python files in tools directory
        for filename in os.listdir(tools_path):
            if filename.endswith('.py') and not filename.startswith('__'):
                tool_name = filename[:-3]  # Remove .py extension
                self._load_tool(tool_name, tools_path)

    def _load_tool(self, tool_name: str, tools_path: str) -> None:
        """Load a single tool module."""
        try:
            # Import the tool module
            spec = importlib.util.spec_from_file_location(
                f"tools.{tool_name}",
                os.path.join(tools_path, f"{tool_name}.py")
            )
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)

                # Extract tool metadata
                if hasattr(module, 'name') and hasattr(module, 'execute'):
                    tool_info = {
                        'name': getattr(module, 'name', tool_name),
                        'description': getattr(module, 'description', ''),
                        'input_schema': getattr(module, 'input_schema', {}),
                        'execute': getattr(module, 'execute'),
                        'module': module
                    }

                    self.available_tools[tool_info['name']] = tool_info
                    print(f"Loaded tool: {tool_info['name']}")
                else:
                    print(f"Warning: Tool {tool_name} missing required attributes (name, execute)")

        except Exception as e:
            print(f"Error loading tool {tool_name}: {e}")

    def _load_tools_via_import(self) -> None:
        """Load tools via package imports (for bundled versions)."""
        tool_names = [
            'activity_text_writer',
            'file_reader',
            'google_drive_reader',
            'record_memory',
            'report_writer',
            'search_knowledge',
        ]
        
        # Try package imports
        for tool_name in tool_names:
            try:
                module = importlib.import_module(f'tools.{tool_name}')
                
                if hasattr(module, 'name') and hasattr(module, 'execute'):
                    tool_info = {
                        'name': getattr(module, 'name', tool_name),
                        'description': getattr(module, 'description', ''),
                        'input_schema': getattr(module, 'input_schema', {}),
                        'execute': getattr(module, 'execute'),
                        'module': module
                    }
                    self.available_tools[tool_info['name']] = tool_info
                    print(f"Loaded tool: {tool_info['name']}")
                else:
                    print(f"Warning: Tool {tool_name} missing required attributes")
            except Exception as e:
                print(f"Error loading tool {tool_name}: {e}")

    def get_available_tools(self) -> List[Dict[str, Any]]:
        """
        Get list of available tools in Bedrock format.

        Returns:
            List of tool specifications for Bedrock API
        """
        tools = []
        for tool_info in self.available_tools.values():
            # Check if tool has dynamic definition function
            module = tool_info.get('module')
            if module and hasattr(module, 'get_tool_definition'):
                try:
                    # Use dynamic tool definition (e.g., for tools with changing parameters)
                    dynamic_def = module.get_tool_definition()
                    tool_spec = {
                        "toolSpec": {
                            "name": dynamic_def.get('name', tool_info['name']),
                            "description": dynamic_def.get('description', tool_info['description']),
                            "inputSchema": {
                                "json": dynamic_def.get('input_schema', tool_info['input_schema'])
                            }
                        }
                    }
                except Exception as e:
                    # Fallback to static definition if dynamic fails
                    print(f"Warning: Failed to get dynamic definition for {tool_info['name']}: {e}")
                    tool_spec = {
                        "toolSpec": {
                            "name": tool_info['name'],
                            "description": tool_info['description'],
                            "inputSchema": {
                                "json": tool_info['input_schema']
                            }
                        }
                    }
            else:
                # Use static tool definition
                tool_spec = {
                    "toolSpec": {
                        "name": tool_info['name'],
                        "description": tool_info['description'],
                        "inputSchema": {
                            "json": tool_info['input_schema']
                        }
                    }
                }
            tools.append(tool_spec)
        return tools

    def execute(self, tool_call: ToolCall) -> str:
        """
        Execute a tool call.

        Args:
            tool_call: The tool call to execute

        Returns:
            String result of the tool execution
        """
        if tool_call.name not in self.available_tools:
            self.last_tool_thinking = None
            return f"Error: Tool '{tool_call.name}' not found"

        tool_info = self.available_tools[tool_call.name]
        execute_func = tool_info['execute']

        try:
            # Validate arguments against schema if provided
            if tool_info['input_schema']:
                self._validate_arguments(tool_call.arguments, tool_info['input_schema'])

            # Execute the tool
            result = execute_func(tool_call.arguments)

            # Handle both string results and ToolResult objects
            if isinstance(result, ToolResult):
                # Store thinking for later display
                self.last_tool_thinking = result.thinking
                return result.content
            else:
                self.last_tool_thinking = None
                return str(result) if not isinstance(result, str) else result

        except Exception as e:
            self.last_tool_thinking = None
            return f"Error executing tool '{tool_call.name}': {str(e)}"

    def _validate_arguments(self, arguments: Dict[str, Any], schema: Dict[str, Any]) -> None:
        """
        Basic argument validation against JSON schema.

        Args:
            arguments: Tool arguments
            schema: JSON schema for validation

        Raises:
            ValueError: If validation fails
        """
        required = schema.get('properties', {}).keys()
        if 'required' in schema:
            required = set(schema['required'])

        # Check required fields
        for field in required:
            if field not in arguments:
                raise ValueError(f"Missing required argument: {field}")

        # Basic type checking
        properties = schema.get('properties', {})
        for arg_name, arg_value in arguments.items():
            if arg_name in properties:
                expected_type = properties[arg_name].get('type')
                if expected_type == 'string' and not isinstance(arg_value, str):
                    raise ValueError(f"Argument '{arg_name}' must be a string")
                elif expected_type == 'number' and not isinstance(arg_value, (int, float)):
                    raise ValueError(f"Argument '{arg_name}' must be a number")
                elif expected_type == 'integer' and not isinstance(arg_value, int):
                    raise ValueError(f"Argument '{arg_name}' must be an integer")
                elif expected_type == 'boolean' and not isinstance(arg_value, bool):
                    raise ValueError(f"Argument '{arg_name}' must be a boolean")

    def reload_tools(self) -> None:
        """Reload all tools from the tools directory."""
        self.available_tools = {}
        self._load_tools()

    def get_tool_info(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """
        Get information about a specific tool.

        Args:
            tool_name: Name of the tool

        Returns:
            Tool information or None if not found
        """
        return self.available_tools.get(tool_name)