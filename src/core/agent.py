"""
Agent orchestration module for the agentic chatbot.

This module coordinates between the language model, conversation history,
and tool execution to provide intelligent responses.
"""

from typing import Any, Optional, List, Callable
from dataclasses import dataclass
import os

from agent_types import Model, ToolExecutor
from .llm import create_claude_haiku_4
from .tool_manager import ToolManager
from .conversation_manager import ConversationManager


@dataclass
class ToolExecution:
    """Information about a tool execution."""
    tool_name: str
    tool_use_id: Optional[str]
    arguments: dict[str, Any]
    result: str
    thinking: Optional[str] = None  # Optional thinking/planning from the tool


@dataclass
class AgentStep:
    """A single step in the agent's reasoning process."""
    thinking: Optional[str]  # Planning/thinking message if any
    tool_executions: List[ToolExecution]  # Tools executed in this step
    response: Optional[str]  # Final response (only on last step)


class Agent:
    """
    Main agent orchestrator that manages conversations and tool usage.

    This class coordinates between the language model and available tools
    to provide intelligent, context-aware responses.
    """

    def __init__(
        self,
        model: Optional[Model] = None,
        tool_manager: Optional[ToolExecutor] = None,
        system_prompt: Optional[str] = None,
        max_iterations: int = 5,
        conversation_manager: Optional[ConversationManager] = None,
    ):
        """
        Initialize the agent.

        Args:
            model: The language model to use (defaults to Claude Haiku 4)
            tool_manager: The tool manager for executing tools
            system_prompt: Optional custom system prompt
            max_iterations: Maximum number of iterations for the agentic loop
            conversation_manager: Optional manager for saving conversations
        """
        self.model = model or self._create_default_model()
        self.tool_manager = tool_manager or ToolManager()
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.conversation_manager = conversation_manager or ConversationManager()
        self.conversation_history: List[dict[str, Any]] = []
        self.conversation_name: Optional[str] = None

    def _create_default_model(self) -> Model:
        """Create the default language model."""
        inference_profile = os.getenv("AWS_BEDROCK_INFERENCE_PROFILE")
        if inference_profile:
            return create_claude_haiku_4(inference_profile=inference_profile)
        return create_claude_haiku_4()
    
    def _generate_conversation_name(self, user_input: str) -> str:
        """
        Generate a conversation name based on the first user message using the LLM.
        
        Uses the language model to create a concise, meaningful title from the user's query.
        
        Args:
            user_input: The user's initial message
        
        Returns:
            A conversation name (5-10 words)
        """
        try:
            # Create a prompt that instructs the model to generate a title
            prompt = f"""Generate a concise, descriptive conversation title (5-10 words max) for this user message, using the same language as their message. Return ONLY the title, no explanation or quotes.

User message: {user_input}

Title:"""
            
            # Call model to generate name
            response = self.model.generate(prompt, [])
            
            # Extract and clean the response
            name = response.message.strip()
            
            # Remove quotes if present
            name = name.strip('"\'')
            
            # Ensure it's not too long
            words = name.split()[:10]
            name = " ".join(words)[:60]
            
            return name if name.strip() else "Conversation"
        except Exception:
            # Fallback to simple extraction if LLM call fails
            text = user_input.strip()
            
            # Remove common question prefixes
            prefixes = ["can you ", "could you ", "please ", "can i ", "how do i ", "what is ", "what are ", "help me "]
            for prefix in prefixes:
                if text.lower().startswith(prefix):
                    text = text[len(prefix):]
                    break
            
            # Take first sentence or first 60 characters
            if "?" in text:
                text = text[:text.index("?")].strip()
            elif "." in text:
                text = text[:text.index(".")].strip()
            
            # Limit to 60 characters and 10 words
            words = text.split()[:10]
            name = " ".join(words)[:60]
            
            return name if name.strip() else "Conversation"
    
    def _save_conversation(self) -> Optional[str]:
        """
        Save the current conversation to a JSON file.
        
        Returns:
            Path to saved file or None if save failed
        """
        try:
            if not self.conversation_name:
                # Generate name from first user message
                if self.conversation_history and self.conversation_history[0].get("role") == "user":
                    self.conversation_name = self._generate_conversation_name(
                        self.conversation_history[0]["content"]
                    )
                else:
                    self.conversation_name = "Conversation"
            
            # Create conversation file if not already created
            if not self.conversation_manager.current_conversation_path:
                self.conversation_manager.create_conversation(self.conversation_name)
            
            # Save the conversation
            metadata = {
                "total_turns": len([m for m in self.conversation_history if m.get("role") == "user"]),
                "last_updated": None  # Will be set by ConversationManager
            }
            
            saved_path = self.conversation_manager.save_conversation(
                self.conversation_history,
                self.conversation_name,
                metadata=metadata
            )
            
            return saved_path
        except Exception as e:
            # Silently fail - don't interrupt the conversation if saving fails
            return None

    def chat(self, user_input: str, on_step: Optional[Callable[[AgentStep], None]] = None) -> tuple[str, List[AgentStep]]:
        """
        Process a user message with the full agentic loop (tools + planning).

        Args:
            user_input: The user's message
            on_step: Optional callback function called for each step as it completes.
                    Receives an AgentStep object.

        Returns:
            Tuple of (final_response, list of agent steps with thinking and tool executions)
        """
        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })

        steps: List[AgentStep] = []
        iteration = 0
        final_response = ""
        
        # Agentic loop
        while iteration < self.max_iterations:
            iteration += 1
            
            # Get response from model
            if iteration == 1:
                # First turn: provide user input and previous history
                response = self.model.generate(user_input, self.conversation_history[:-1])
            else:
                # Subsequent turns: continue based on tool results
                response = self.model.generate("", self.conversation_history, continue_conversation=True)
            
            # Collect information about this step
            step_thinking = response.thinking
            step_tool_executions: List[ToolExecution] = []
            
            # Execute tools if any were called
            if response.tool_calls:
                for tool_call in response.tool_calls:
                    result = self.tool_manager.execute(tool_call)
                    thinking = getattr(self.tool_manager, 'last_tool_thinking', None)
                    
                    step_tool_executions.append(ToolExecution(
                        tool_name=tool_call.name,
                        tool_use_id=tool_call.tool_use_id,
                        arguments=tool_call.arguments,
                        result=result,
                        thinking=thinking
                    ))
                
                # Add agent response with tool calls to history
                self.conversation_history.append({
                    "role": "agent",
                    "content": response.message if response.message else "",
                    "tool_calls": [
                        {
                            "name": tc.name,
                            "arguments": tc.arguments,
                            "tool_use_id": tc.tool_use_id
                        }
                        for tc in response.tool_calls
                    ],
                    "tool_results": [
                        {
                            "tool_call": {
                                "name": exec.tool_name,
                                "arguments": exec.arguments,
                                "tool_use_id": exec.tool_use_id
                            },
                            "result": exec.result
                        }
                        for exec in step_tool_executions
                    ],
                })
                
                # Record this step (with tools but no final response yet)
                step = AgentStep(
                    thinking=step_thinking,
                    tool_executions=step_tool_executions,
                    response=None
                )
                steps.append(step)
                
                # Call callback if provided
                if on_step:
                    on_step(step)
            else:
                # No tools called - this is the final response
                final_response = response.message
                self.conversation_history.append({
                    "role": "agent",
                    "content": response.message,
                    "tool_calls": [],
                    "tool_results": [],
                })
                
                # Record final step
                step = AgentStep(
                    thinking=step_thinking,
                    tool_executions=[],
                    response=response.message
                )
                steps.append(step)
                
                # Call callback if provided
                if on_step:
                    on_step(step)
                break
        
        # Ensure we always have a final response message
        # If loop exited with tools still being executed, generate final response
        if not final_response:
            final_thinking = None
            try:
                # Get final response from model
                final_response_obj = self.model.generate("", self.conversation_history, continue_conversation=True)
                final_thinking = final_response_obj.thinking
                final_response = final_response_obj.message
                
                # Add final response to history
                self.conversation_history.append({
                    "role": "agent",
                    "content": final_response,
                    "tool_calls": [],
                    "tool_results": [],
                })
                
                # Record final step
                final_step = AgentStep(
                    thinking=final_thinking,
                    tool_executions=[],
                    response=final_response
                )
                steps.append(final_step)
                
                # Call callback if provided
                if on_step:
                    on_step(final_step)
            except Exception as e:
                # Fallback to basic response if model call fails
                final_response = f"Completed tool executions. (Note: Unable to generate final response: {str(e)})"
                
                # Record fallback final step
                fallback_step = AgentStep(
                    thinking=None,
                    tool_executions=[],
                    response=final_response
                )
                steps.append(fallback_step)
                
                if on_step:
                    on_step(fallback_step)
        
        # Save the conversation after each exchange
        self._save_conversation()
        
        return final_response, steps

    def get_conversation_history(self) -> List[dict[str, Any]]:
        """
        Get the current conversation history.

        Returns:
            List of conversation messages
        """
        return self.conversation_history.copy()

    def clear_history(self) -> None:
        """Clear the conversation history."""
        self.conversation_history = []

    def set_system_prompt(self, prompt: str) -> None:
        """
        Update the system prompt.

        Args:
            prompt: New system prompt
        """
        self.system_prompt = prompt
        # Note: This would require recreating the model with the new prompt
        # For now, we'll just store it for future reference