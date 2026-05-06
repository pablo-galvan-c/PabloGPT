"""
CLI interface for the agentic chatbot.


This module provides a rich terminal interface for interacting with an agent.
It is independent from backend implementation to allow for web interfaces later.
"""


from typing import Any, Optional
import json
import os
import sys
import argparse

from agent_types import AgentResponse
from core.agent import Agent
from core.google_auth import login_interactive, logout, get_status
from core.command_handler import CommandHandler
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.text import Text
from rich import box



# ==============================================================================
# CLI Interface
# ==============================================================================



class ChatbotCLI:
    """Rich-based CLI interface for the chatbot."""

    def __init__(self, agent: Agent):
        """
        Initialize the CLI.

        Args:
            agent: The agent to use for responses
        """
        self.console = Console()
        self.agent = agent
        self.command_handler = CommandHandler(cli=self)
        self.first_message = True


    def _display_welcome(self) -> None:
        """Display welcome message."""
        welcome_text = Text("🤖 PabloGPT Agentic Chatbot", style="bold cyan")
        welcome_panel = Panel(
            welcome_text,
            expand=False,
            style="cyan",
            box=box.HORIZONTALS,
            padding=(0, 0),
        )
        self.console.print(welcome_panel)
        self.console.print(
            Text("Type your message and press Enter to send.", style="dim")
        )
        self.console.print(
            Text("Press Ctrl+C to exit.\n", style="dim yellow")
        )
        
        # Display conversation directory info
        from pathlib import Path
        conv_dir = str(Path.home() / ".pablogpt" / "conversations")
        self.console.print(
            Text(f"💾 Conversations will be saved to: {conv_dir}", style="dim green")
        )


    def _display_agent_step(self, step) -> None:
        """Display an agent step as it completes."""
        # Display thinking/planning if any
        if step.thinking:
            thinking_panel = Panel(
                Text(step.thinking, style="dim"),
                title="Planning",
                style="blue",
                expand=False,
                box=box.HORIZONTALS,
                padding=(0, 0),
            )
            self.console.print(thinking_panel)
        
        # Display tool executions if any
        if step.tool_executions:
            self.console.print(Text("\nCalling Tools:", style="yellow bold"))
            for tool_exec in step.tool_executions:
                # Display tool thinking if any
                if tool_exec.thinking:
                    thinking_panel = Panel(
                        Text(tool_exec.thinking, style="dim"),
                        title=f"Planning for {tool_exec.tool_name}",
                        style="blue",
                        expand=False,
                        box=box.HORIZONTALS,
                        padding=(0, 0),
                    )
                    self.console.print(thinking_panel)
                
                tool_text = f"  • {tool_exec.tool_name}"
                self.console.print(Text(tool_text, style="yellow"))
                args_text = json.dumps(tool_exec.arguments, indent=4)
                self.console.print(Text(args_text, style="dim yellow"))
        
        # Display final response if any (only on last step)
        if step.response:
            message_panel = Panel(
                Markdown(step.response),
                title="PabloGPT",
                style="cyan",
                expand=False,
                box=box.HORIZONTALS,
                padding=(0, 0),
            )
            self.console.print(message_panel)


    def _display_user_message(self, message: str) -> None:
        """Display user message in the console."""
        user_text = Text(f"You: {message}", style="green")
        self.console.print(user_text)
    
    def _on_conversation_loaded(self, conversation_name: str) -> None:
        """Handle when a conversation is loaded."""
        self.console.print()
        self.console.print(
            Text(f"📂 Loaded conversation: {conversation_name}", style="green")
        )
        self.console.print()
        self.first_message = True  # Reset to show save confirmation on next message


    def _display_agent_response(self, response: AgentResponse) -> None:
        """Display agent response in the console."""
        # Display thinking if available
        if response.thinking:
            thinking_panel = Panel(
                Text(response.thinking, style="dim"),
                title="Thinking",
                style="blue",
                expand=False,
                box=box.HORIZONTALS,
                padding=(0, 0),
            )
            self.console.print(thinking_panel)


        # Display main message
        message_panel = Panel(
            Markdown(response.message),
            title="Agent",
            style="cyan",
            expand=False,
            box=box.HORIZONTALS,
            padding=(0, 0),
        )
        self.console.print(message_panel)


        # Display tool calls if any
        if response.tool_calls:
            self.console.print(Text("\nTools Called:", style="yellow bold"))
            for tool_call in response.tool_calls:
                tool_text = f"  • {tool_call.name}"
                self.console.print(Text(tool_text, style="yellow"))
                args_text = json.dumps(tool_call.arguments, indent=4)
                self.console.print(Text(args_text, style="dim yellow"))


                # Execute the tool and display result
                result = self.tool_executor.execute(tool_call)


    def run(self) -> None:
        """Run the CLI chatbot."""
        self._display_welcome()

        try:
            while True:
                # Get user input
                user_input = self.console.input(
                    Text("You: ", style="green bold")
                )

                if not user_input.strip():
                    continue
                
                # Check if this is a command
                if self.command_handler.is_command(user_input):
                    # Execute command with context
                    context = {
                        'agent': self.agent,
                        'console': self.console,
                        'on_conversation_loaded': self._on_conversation_loaded
                    }
                    
                    result = self.command_handler.execute_command(user_input, context)
                    if result:
                        self.console.print(Text(result, style="yellow"))
                    self.console.print()
                else:
                    # Regular chat message
                    # Get response from agent (handles full agentic loop internally)
                    # Pass callback to display steps as they complete
                    final_response, steps = self.agent.chat(user_input, on_step=self._display_agent_step)
                    
                    # Display conversation file info on first message
                    if self.first_message:
                        self.first_message = False
                        saved_path = self.agent.conversation_manager.get_current_path()
                        if saved_path:
                            self.console.print(
                                Text(f"📝 Conversation saved as: {self.agent.conversation_name}", style="dim green")
                            )
                    
                    self.console.print()  # Add spacing

        except KeyboardInterrupt:
            self.console.print(
                Text("\n\nGoodbye! 👋", style="cyan bold")
            )



def _create_model(model_name: str = "claude-haiku-4", tools: list = None) -> Any:
    """
    Create and return a model instance.
    
    Args:
        model_name: Name of the model to create (e.g., "claude-haiku-4", "claude-sonnet-4")
        tools: Optional list of tools to attach to the model
    
    Returns:
        Initialized model instance
    """
    from core.llm import ModelConfigs, BedrockModel
    
    inference_profile = os.getenv("AWS_BEDROCK_INFERENCE_PROFILE")
    config = ModelConfigs.get_model_config(model_name)
    
    if tools:
        config["tools"] = tools
    
    if inference_profile:
        config["inference_profile"] = inference_profile
    
    return BedrockModel(**config)


def _init_chatbot(console: Console, model_name: str = "claude-haiku-4") -> Optional[tuple]:
    """
    Initialize the chatbot and return (agent, cli).
    
    Args:
        console: Rich console for output
        model_name: Name of the model to use (default: "claude-haiku-4")
    
    Returns:
        Tuple of (agent, cli) if successful, None otherwise
    """
    inference_profile = os.getenv("AWS_BEDROCK_INFERENCE_PROFILE")

    # Initialize components
    try:
        # Load tools first
        from core.tool_manager import ToolManager
        tool_manager = ToolManager()  # Load tools dynamically from tools/ directory
        available_tools = tool_manager.get_available_tools()
        
        console.print(f"[dim]Loaded {len(available_tools)} tool(s): {', '.join([t['toolSpec']['name'] for t in available_tools])}[/dim]")

        # Display model info
        if inference_profile:
            console.print(f"[dim]Using Bedrock inference profile: {inference_profile}[/dim]")
        console.print(f"[dim]Using model: {model_name}[/dim]")

        # Create model with tools
        model = _create_model(model_name, available_tools)

        # Create agent with model and tool manager
        agent = Agent(model=model, tool_manager=tool_manager)

        # Create CLI
        cli = ChatbotCLI(agent=agent)
        
        return (agent, cli)
    except Exception as e:
        console.print(f"[red]Error initializing chatbot: {e}[/red]")
        console.print("[yellow]Make sure your AWS credentials are properly configured.[/yellow]")
        if not inference_profile:
            console.print("[yellow]Also set AWS_BEDROCK_INFERENCE_PROFILE to the profile ID or ARN that contains your model.[/yellow]")
        return None



def main() -> None:
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        prog="PabloGPT",
        description="Agentic chatbot with Google Drive integration"
    )
    parser.add_argument(
        "--login",
        action="store_true",
        help="Authenticate with Google Drive"
    )
    parser.add_argument(
        "--logout",
        action="store_true",
        help="Remove Google Drive credentials"
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Check Google Drive authentication status"
    )
    
    args = parser.parse_args()
    console = Console()
    
    # Handle authentication commands
    if args.login:
        success = login_interactive()
        sys.exit(0 if success else 1)
    
    if args.logout:
        logout()
        sys.exit(0)
    
    if args.status:
        print(get_status())
        sys.exit(0)
    
    # Initialize and run chatbot
    result = _init_chatbot(console)
    if result is None:
        sys.exit(1)
    
    agent, cli = result
    cli.run()


if __name__ == "__main__":
    main()