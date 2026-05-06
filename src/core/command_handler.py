"""
Command handler for CLI commands.

Handles commands like /help, /load, /chats that users can type in the chat.
"""

import os
import json
from pathlib import Path
from typing import Optional, Callable, List, Dict, Any
from datetime import datetime


class Command:
    """Base class for a command."""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
    
    def execute(self, args: List[str], context: Dict[str, Any]) -> Optional[str]:
        """
        Execute the command.
        
        Args:
            args: Command arguments
            context: Context dict with references to agent, console, etc.
        
        Returns:
            Response string or None
        """
        raise NotImplementedError


class HelpCommand(Command):
    """Displays available commands."""
    
    def __init__(self, command_registry: Dict[str, Command]):
        super().__init__("help", "Show available commands")
        self.command_registry = command_registry
    
    def execute(self, args: List[str], context: Dict[str, Any]) -> Optional[str]:
        """Execute help command."""
        console = context.get("console")
        
        if console:
            from rich.table import Table
            from rich.console import Console
            
            table = Table(title="Available Commands", show_header=True, header_style="bold cyan")
            table.add_column("Command", style="yellow")
            table.add_column("Description", style="dim")
            
            for cmd_name, cmd in sorted(self.command_registry.items()):
                table.add_row(f"/{cmd_name}", cmd.description)
            
            console.print(table)
        else:
            # Fallback for when console not available
            output = "Available Commands:\n"
            for cmd_name, cmd in sorted(self.command_registry.items()):
                output += f"  /{cmd_name}: {cmd.description}\n"
            print(output)
        
        return None  # Help is displayed directly, not as a message


class ChatsCommand(Command):
    """Shows all saved conversations."""
    
    def __init__(self):
        super().__init__("chats", "Show all saved conversations with timestamps")
    
    def execute(self, args: List[str], context: Dict[str, Any]) -> Optional[str]:
        """Execute chats command."""
        from rich.table import Table
        
        console = context.get("console")
        if not console:
            return "Error: No console available"
        
        agent = context.get("agent")
        if not agent:
            return "Error: No agent available"
        
        try:
            # Get conversation files
            conv_dir = agent.conversation_manager.conversations_dir
            conversations = []
            
            if os.path.exists(conv_dir):
                for filename in os.listdir(conv_dir):
                    if filename.endswith('.json'):
                        filepath = os.path.join(conv_dir, filename)
                        # Get modification time
                        mod_time = os.path.getmtime(filepath)
                        
                        # Try to read conversation name from JSON
                        try:
                            with open(filepath, 'r', encoding='utf-8') as f:
                                data = json.load(f)
                                conv_name = data.get('name', filename[:-5])
                        except:
                            conv_name = filename[:-5]
                        
                        conversations.append({
                            'name': conv_name,
                            'filename': filename,
                            'mod_time': mod_time,
                            'mod_time_str': datetime.fromtimestamp(mod_time).strftime("%Y-%m-%d %H:%M:%S")
                        })
            
            # Sort by modification time (most recent first)
            conversations.sort(key=lambda x: x['mod_time'], reverse=True)
            
            if not conversations:
                console.print("[yellow]No conversations found.[/yellow]")
                return None
            
            # Display as table
            table = Table(title=f"Conversations ({len(conversations)} total)", show_header=True, header_style="bold cyan")
            table.add_column("Conversation Name", style="green")
            table.add_column("Last Modified", style="dim")
            
            for conv in conversations:
                table.add_row(conv['name'], conv['mod_time_str'])
            
            console.print(table)
            return None
            
        except Exception as e:
            return f"Error listing conversations: {str(e)}"


class LoadCommand(Command):
    """Load a saved conversation."""
    
    def __init__(self):
        super().__init__("load", "Load a saved conversation interactively")
    
    def execute(self, args: List[str], context: Dict[str, Any]) -> Optional[str]:
        """Execute load command."""
        from rich.console import Console
        from rich.table import Table
        
        console = context.get("console")
        agent = context.get("agent")
        on_conversation_loaded = context.get("on_conversation_loaded")
        
        if not console or not agent:
            return "Error: Missing context"
        
        try:
            # Get available conversations
            conv_dir = agent.conversation_manager.conversations_dir
            conversations = []
            
            if not os.path.exists(conv_dir):
                console.print("[yellow]No conversations found.[/yellow]")
                return None
            
            for filename in os.listdir(conv_dir):
                if filename.endswith('.json'):
                    filepath = os.path.join(conv_dir, filename)
                    mod_time = os.path.getmtime(filepath)
                    
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            conv_name = data.get('name', filename[:-5])
                    except:
                        conv_name = filename[:-5]
                    
                    conversations.append({
                        'name': conv_name,
                        'filepath': filepath,
                        'mod_time': mod_time,
                        'mod_time_str': datetime.fromtimestamp(mod_time).strftime("%Y-%m-%d %H:%M:%S")
                    })
            
            if not conversations:
                console.print("[yellow]No conversations found.[/yellow]")
                return None
            
            # Sort by modification time (most recent first)
            conversations.sort(key=lambda x: x['mod_time'], reverse=True)
            
            # Interactive selection
            selected_index = self._interactive_select(console, conversations)
            
            if selected_index is None:
                console.print("[yellow]Load cancelled.[/yellow]")
                return None
            
            selected_conv = conversations[selected_index]
            
            # Load the conversation
            try:
                with open(selected_conv['filepath'], 'r', encoding='utf-8') as f:
                    conv_data = json.load(f)
                
                # Clear current history and load new one
                agent.conversation_history = conv_data.get('history', [])
                agent.conversation_name = conv_data.get('name', 'Loaded Conversation')
                
                # Update conversation manager path
                agent.conversation_manager.current_conversation_path = selected_conv['filepath']
                agent.conversation_manager.current_conversation_name = agent.conversation_name
                
                # Callback if provided
                if on_conversation_loaded:
                    on_conversation_loaded(agent.conversation_name)
                
                console.print(f"[green]✓ Loaded conversation: {agent.conversation_name}[/green]")
                
                # Display the conversation history
                self._display_conversation_history(console, agent.conversation_history)
                
                return None
                
            except Exception as e:
                return f"Error loading conversation: {str(e)}"
        
        except Exception as e:
            return f"Error in load command: {str(e)}"
    
    def _display_conversation_history(self, console, history: List[Dict[str, Any]]) -> None:
        """
        Display a conversation history nicely in the console.
        
        Args:
            console: Rich console object
            history: List of message dictionaries from conversation
        """
        from rich.panel import Panel
        from rich.markdown import Markdown
        from rich.text import Text
        from rich import box
        
        if not history:
            console.print("[dim]No messages in conversation.[/dim]")
            return
        
        console.print()  # Add spacing
        console.print("[cyan bold]Conversation History:[/cyan bold]\n")
        
        for msg in history:
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')
            
            if role == 'user':
                # Display user message
                user_text = Text(f"You: {content}", style="green")
                console.print(user_text)
            
            elif role == 'agent' or role == 'assistant':
                # Display agent response
                if content:
                    try:
                        message_panel = Panel(
                            Markdown(content),
                            title="PabloGPT",
                            style="cyan",
                            expand=False,
                            box=box.HORIZONTALS,
                            padding=(0, 0),
                        )
                        console.print(message_panel)
                    except Exception:
                        # Fallback to plain text if markdown fails
                        console.print(content)
                
                # Display tool calls if any
                tool_calls = msg.get('tool_calls', [])
                if tool_calls:
                    console.print(Text("\nTools Called:", style="yellow bold"))
                    for tool_call in tool_calls:
                        tool_name = tool_call.get('name', 'unknown')
                        tool_text = f"  • {tool_name}"
                        console.print(Text(tool_text, style="yellow"))
        
        console.print()  # Add spacing

    
    def _interactive_select(self, console, conversations: List[Dict]) -> Optional[int]:
        """
        Display an interactive selector for conversations using questionary.
        
        Returns the index of the selected conversation or None if cancelled.
        """
        try:
            import questionary
        except ImportError:
            # Fallback to simpler selection if questionary not available
            console.print("[yellow]Install 'questionary' for better interactive selection: pip install questionary[/yellow]")
            return self._interactive_select_fallback(console, conversations)
        
        if not conversations:
            return None
        
        # Build choices with metadata
        choices = [
            questionary.Choice(
                f"{conv['name']} ({conv['mod_time_str']})",
                value=i
            )
            for i, conv in enumerate(conversations)
        ]
        
        console.print()
        result = questionary.select(
            "Select a conversation:",
            choices=choices
        ).ask()
        
        if result is None:
            return None
        
        return result
    
    def _interactive_select_fallback(self, console, conversations: List[Dict]) -> Optional[int]:
        """
        Fallback selection method without questionary (original implementation).
        """
        from rich.table import Table
        from rich.text import Text
        import sys
        
        if not conversations:
            return None
        
        # Display all conversations with numbers
        table = Table(show_header=True, header_style="bold cyan")
        table.add_column("#", width=3)
        table.add_column("Conversation Name", style="green")
        table.add_column("Last Modified", style="dim")
        
        for i, conv in enumerate(conversations):
            table.add_row(
                Text(str(i), style="yellow bold"),
                Text(conv['name']),
                conv['mod_time_str']
            )
        
        console.print("\n[cyan bold]Select a conversation:[/cyan bold]\n")
        console.print(table)
        
        # Simple numbered input
        try:
            user_input = console.input("[yellow]Enter conversation number (0-{}): [/yellow]".format(len(conversations) - 1))
            idx = int(user_input.strip())
            if 0 <= idx < len(conversations):
                return idx
            else:
                console.print("[red]Invalid selection.[/red]")
                return None
        except ValueError:
            console.print("[red]Invalid input.[/red]")
            return None
        except KeyboardInterrupt:
            return None


class ModelCommand(Command):
    """Switch to a different model."""
    
    def __init__(self):
        super().__init__("model", "Switch to a different model interactively (e.g., /model or /model nova-lite)")
    
    def execute(self, args: List[str], context: Dict[str, Any]) -> Optional[str]:
        """Execute model command."""
        console = context.get("console")
        agent = context.get("agent")
        
        if not console or not agent:
            return "Error: Console or agent not available"
        
        # Import here to avoid circular imports
        from .llm import ModelConfigs, BedrockModel
        import os
        
        available_models = sorted(ModelConfigs.MODELS.keys())
        models_info = [
            {
                'name': model_name,
                'model_id': ModelConfigs.MODELS[model_name]
            }
            for model_name in available_models
        ]
        
        # If args provided, use that model directly
        if args:
            model_name = args[0].lower()
            if model_name not in ModelConfigs.MODELS:
                return f"Unknown model: {model_name}. Available: {', '.join(available_models)}"
        else:
            # Interactive selection
            selected_index = self._interactive_select(console, models_info)
            if selected_index is None:
                console.print("[yellow]Model selection cancelled.[/yellow]")
                return None
            model_name = models_info[selected_index]['name']
        
        # Switch to the model
        try:
            tool_manager = agent.tool_manager
            available_tools = tool_manager.get_available_tools()
            
            # Get model configuration
            config = ModelConfigs.get_model_config(model_name)
            config["tools"] = available_tools
            
            # Add inference profile if set
            inference_profile = os.getenv("AWS_BEDROCK_INFERENCE_PROFILE")
            if inference_profile:
                config["inference_profile"] = inference_profile
            
            # Create and set new model
            new_model = BedrockModel(**config)
            agent.model = new_model
            
            console.print(f"[green]Model switched to: {model_name}[/green]")
            return None
            
        except Exception as e:
            return f"Error switching model: {str(e)}"
    
    def _interactive_select(self, console, models_info: List[Dict]) -> Optional[int]:
        """
        Display an interactive selector for models using questionary.
        
        Returns the index of the selected model or None if cancelled.
        """
        try:
            import questionary
        except ImportError:
            # Fallback to simpler selection if questionary not available
            console.print("[yellow]Install 'questionary' for better interactive selection: pip install questionary[/yellow]")
            return self._interactive_select_fallback(console, models_info)
        
        if not models_info:
            return None
        
        # Build choices with metadata
        choices = [
            questionary.Choice(
                f"{model['name']} - {model['model_id']}",
                value=i
            )
            for i, model in enumerate(models_info)
        ]
        
        console.print()
        result = questionary.select(
            "Select a model:",
            choices=choices
        ).ask()
        
        if result is None:
            return None
        
        return result
    
    def _interactive_select_fallback(self, console, models_info: List[Dict]) -> Optional[int]:
        """
        Fallback selection method without questionary (simple numbered input).
        """
        from rich.table import Table
        from rich.text import Text
        
        if not models_info:
            return None
        
        # Display all models with numbers
        table = Table(show_header=True, header_style="bold cyan")
        table.add_column("#", width=3)
        table.add_column("Model Name", style="green")
        table.add_column("Model ID", style="dim")
        
        for i, model in enumerate(models_info):
            table.add_row(
                Text(str(i), style="yellow bold"),
                Text(model['name']),
                model['model_id']
            )
        
        console.print("\n[cyan bold]Select a model:[/cyan bold]\n")
        console.print(table)
        
        # Simple numbered input
        try:
            user_input = console.input("[yellow]Enter model number (0-{}): [/yellow]".format(len(models_info) - 1))
            idx = int(user_input.strip())
            if 0 <= idx < len(models_info):
                return idx
            else:
                console.print("[red]Invalid selection.[/red]")
                return None
        except ValueError:
            console.print("[red]Invalid input.[/red]")
            return None
        except KeyboardInterrupt:
            return None



class CommandHandler:
    """Handles command execution and routing."""
    
    def __init__(self, cli=None):
        """Initialize command handler with built-in commands.
        
        Args:
            cli: Optional reference to ChatbotCLI for context in commands
        """
        self.commands: Dict[str, Command] = {}
        self.cli = cli
        
        # Register commands
        help_cmd = HelpCommand(self.commands)
        self.commands['help'] = help_cmd
        self.commands['chats'] = ChatsCommand()
        self.commands['load'] = LoadCommand()
        self.commands['model'] = ModelCommand()
    
    def is_command(self, text: str) -> bool:
        """Check if text is a command."""
        return text.strip().startswith('/')
    
    def parse_command(self, text: str) -> tuple[str, List[str]]:
        """
        Parse a command from text.
        
        Returns:
            Tuple of (command_name, args)
        """
        text = text.strip()
        if not text.startswith('/'):
            return "", []
        
        parts = text[1:].split()
        if not parts:
            return "", []
        
        command_name = parts[0].lower()
        args = parts[1:]
        
        return command_name, args
    
    def execute_command(self, text: str, context: Dict[str, Any]) -> Optional[str]:
        """
        Execute a command and return the result.
        
        Args:
            text: Command text (should start with /)
            context: Context dict with agent, console, etc.
        
        Returns:
            Response string or None
        """
        command_name, args = self.parse_command(text)
        
        if command_name not in self.commands:
            return f"Unknown command: /{command_name}. Type /help for available commands."
        
        # Add cli to context if available
        if self.cli and "cli" not in context:
            context["cli"] = self.cli
        
        try:
            return self.commands[command_name].execute(args, context)
        except Exception as e:
            return f"Error executing command: {str(e)}"
