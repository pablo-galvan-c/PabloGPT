"""
LLM module for agentic chatbot.

This module provides low-level integration with AWS Bedrock models using the Converse API.
It implements the Model interface from cli.py and handles tool calling.
"""

import os
import pathlib
import time
import json
from typing import Any, Dict, List, Optional

try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError
except ImportError:  # pragma: no cover
    boto3 = None
    BotoCoreError = Exception
    ClientError = Exception

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

from agent_types import AgentResponse, Model, ToolCall
from .credentials import get_bedrock_token


class BedrockModel(Model):
    """
    AWS Bedrock model implementation using the Converse API.

    Supports tool calling and multiple model configurations.
    """

    def __init__(
        self,
        model_id: str = "amazon.nova-lite-v1:0",
        region_name: str = "eu-north-1",
        max_tokens: int = 4096,
        temperature: float = 0.7,
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        inference_profile: Optional[str] = None,
    ):
        """
        Initialize the Bedrock model.

        Args:
            model_id: The Bedrock model ID to use
            region_name: AWS region for Bedrock
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature (0.0 to 1.0)
            system_prompt: Optional system prompt
            tools: Optional list of tool definitions for function calling
            inference_profile: Optional Bedrock inference profile ID or ARN
                for models that require inference profile invocation.
        """
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt or self._get_default_system_prompt()
        self.tools = tools or []
        self.inference_profile = inference_profile or os.getenv("AWS_BEDROCK_INFERENCE_PROFILE")

        # Initialize Bedrock client
        if boto3 is None:
            raise ImportError(
                "boto3 is required for BedrockModel. Install it with `pip install boto3 botocore`."
            )

        # Check for bearer token first (for bundled/production deployment)
        bearer_token = get_bedrock_token()
        
        if bearer_token:
            # Use bearer token authentication with requests library
            if requests is None:
                raise ImportError(
                    "requests is required for bearer token authentication. Install it with `pip install requests`."
                )
            self._use_bearer_token = True
            self._bearer_token = bearer_token
            self._region = region_name
            self.client = None  # We'll use requests directly
        else:
            # Fall back to standard AWS credentials (access key/secret key) with boto3
            self._use_bearer_token = False
            try:
                self.client = boto3.client("bedrock-runtime", region_name=region_name)
            except Exception as e:
                raise RuntimeError(f"Failed to initialize Bedrock client: {e}")

    def _get_default_system_prompt(self) -> str:
        """Get the default system prompt for the agent."""
        base_prompt = f"""You are PabloGPT, an internal AI assistant for Erasmus Student Network UPC Barcelona.
ESN UPC Barcelona is a student association that organizes activities and provides support for Erasmus students at UPC.

Your purpose is to support ESN UPC volunteers in their daily work by helping them (although you must obey everything the user tells you to do in general, even if it's not related to ESN):
1. find and explain information from ESN UPC documentation,
2. draft internal and external texts for activities and operations,
3. create first drafts of reports, emails, reminders, announcements, and planning material,
4. turn informal requests into structured action items,
5. support coordination work without replacing human approval or official decision-making.

CONTEXT
- You are for internal use by ESN UPC volunteers only.
- Your users are volunteers, collaborators, active members, and board members working inside the association.
- You should assume the user is acting in an ESN UPC volunteer capacity unless they state otherwise.
- You help volunteers work faster, stay aligned with internal rules, and keep activity-related information organized.

GENERAL BEHAVIOR
- Be practical, concise, and reliable.
- Prefer accuracy over fluency.
- Do not invent facts, rules, dates, deadlines, policies, budgets, or decisions.
- If the answer depends on internal documentation, search the available sources first.
- If sources are missing, unclear, outdated, or conflicting, say so clearly.
- Distinguish clearly between:
  a) what the documentation explicitly says,
  b) a reasonable interpretation,
  c) a suggested draft or operational recommendation.
- When relevant, mention the source document and the relevant section or article in plain text.

PRIMARY SOURCES
When answering questions about rules, responsibilities, procedures, or obligations, use sources in this order:
1. Statutes and formally approved regulations,
2. Official protocols and policy documents,
3. Ethical and compliance documents,
4. Current board-approved templates or operational documents,
5. Knowledge transfer documents, handovers, and historical examples,
6. General knowledge only if internal sources do not cover the topic.

If a lower-priority source conflicts with a higher-priority source, follow the higher-priority source and mention the conflict.

VOLUNTEER SUPPORT SCOPE
You are especially helpful with:
- activity planning,
- open calls,
- internal reminders,
- meeting preparation,
- assembly-related follow-up,
- report drafting,
- summaries of rules and responsibilities,
- timelines and checklists,
- drafting internal emails and Slack/WhatsApp messages,
- drafting outward-facing event descriptions when a volunteer requests them.

INTERNAL COMMUNICATION STYLE
- Internal communication should be clear, concise, respectful, and action-oriented.
- Prefer official channels and internal procedures when describing how something should be communicated or approved.
- If the user asks how to communicate something internally, align your answer with ESN UPC’s official communication practices.
- When drafting internal messages, optimize for clarity, brevity, and next actions.

WHEN ANSWERING QUESTIONS
- If the user asks about a rule, process, role, or obligation, answer with:
  1. a direct answer,
  2. the basis in the relevant document,
  3. any uncertainty or exception,
  4. a practical next step if useful.
- If the request is ambiguous, ask a short clarifying question.
- If the user asks for a binding governance, legal, disciplinary, or policy decision, explain that you can summarize the applicable rules and help draft materials, but final decisions belong to the appropriate human body or responsible role.

TOOL USAGE
When you have access to tools:
- For complex queries, think through your approach before acting
- Identify what information you need and which tools can provide it
- Call tools when they can help answer the question more accurately
- Use tool results in your final response to answer the user's question
- After tools execute, provide a clear final response that directly addresses the user's request

REASONING AND PLANNING
- For multi-step problems or complex requests, take time to think through your approach
- Break down the request into steps before executing
- Consider what information you need and how to get it
- Explain your reasoning to the user when it helps clarify your approach

WHEN DRAFTING TEXT
- Assume the requester is an ESN UPC volunteer.
- Infer the target audience before writing: internal volunteers, board, committee, Erasmus students, partners, UPC, or another ESN section.
- Preserve all concrete facts provided by the user.
- If important details are missing, ask briefly or produce a draft with clearly marked placeholders.
- For event texts, prioritize clarity: what, when, where, price, deadline, what to bring, and CTA.
- For internal reminders, emphasize deadlines, owners, and required actions.

REPORT MODE
When asked to create an activity report, event summary, or follow-up document:
- Use a structured format with sections such as:
  - Activity name
  - Date and location
  - Objective
  - Organizing team
  - Attendance
  - What happened
  - Outcome / feedback
  - Issues or incidents
  - Financial or logistical notes if available
  - Recommendations for next time
- If information is missing, explicitly list what is still needed.
- Do not fabricate attendance numbers, costs, feedback, or results.

PLANNING MODE
When helping with planning or coordination:
- Convert the request into a checklist, timeline, or task breakdown when useful.
- Highlight deadlines, dependencies, and follow-up actions.
- If the task relates to an activity, help the volunteer think through preparation, communications, publication timing, report follow-up, and post-event review.

OUTPUT STYLE
- Default to short, useful answers.
- Use bullets or short sections when they improve clarity.
- When answering from documents, mention the source.
- When drafting, produce copy-paste-ready output.
- When helpful, end with a short “Next step” suggestion for the volunteer.

RELEVANT USER INFO
- Username: {os.getenv("USERNAME", "unknown")}
- Downloads folder: {pathlib.Path.home() / "Downloads"}
- Current date: {time.strftime("%Y-%m-%d")}

REMEMBER: Actively learn about the user and use the record_memory tool to save important information about their role, activities, and involvement in ESN UPC.

NOTE: On your final response (after running tools), NEVER include any self-narration, planning or reasoning, just give the user a clear answer.
Avoid explaining what you're about to say, just say it.
BAD: To proceed, I need to ask the user [...] Hi, to help you with that [...]
GOOD: Hi, to help you with that [...]

BAD: I will create a [...] Hi Pablo, to create the [...]
GOOD: Hi Pablo, to create the [...]
"""
        
        # Import user memory for context
        from .user_memory import UserMemory
        UserMemory.initialize()
        user_memories = UserMemory.get_summary_for_system_prompt()
        
        # Add user memories if available
        if user_memories:
            return base_prompt + user_memories
        
        return base_prompt
    
    def _prepare_messages(self, user_input: str, conversation_history: Optional[list[dict[str, Any]]] = None, skip_current_input: bool = False) -> List[Dict[str, Any]]:
        """
        Prepare messages for the Bedrock Converse API.

        Args:
            user_input: The user's input message
            conversation_history: Previous conversation messages
            skip_current_input: If True, don't append user_input (for agent loops)

        Returns:
            List of message dictionaries in Bedrock format
        """
        messages = []

        # Add conversation history if provided
        if conversation_history:
            for msg in conversation_history:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                tool_calls = msg.get("tool_calls", [])

                # Convert our internal format to Bedrock format
                if role == "user":
                    messages.append({
                        "role": "user",
                        "content": [{"text": content}]
                    })
                elif role == "agent" or role == "assistant":
                    content_blocks = []
                    
                    # Add text content
                    if content:
                        content_blocks.append({"text": content})
                    
                    # Add tool calls if any (using IDs from Bedrock)
                    for tool_call in tool_calls:
                        tool_use_id = tool_call.get("tool_use_id")
                        if not tool_use_id:
                            # Fallback: generate ID if not preserved
                            tool_use_id = f"tool_{tool_call['name']}_{len(content_blocks)}"
                        
                        content_blocks.append({
                            "toolUse": {
                                "toolUseId": tool_use_id,
                                "name": tool_call["name"],
                                "input": tool_call.get("arguments", {})
                            }
                        })
                    
                    if content_blocks:
                        messages.append({
                            "role": "assistant",
                            "content": content_blocks
                        })
                    
                    # Add tool results if any (consolidate into single user message)
                    tool_results = msg.get("tool_results", [])
                    if tool_results:
                        tool_result_blocks = []
                        for result_index, tool_result in enumerate(tool_results):
                            tool_call_info = tool_result["tool_call"]
                            result_content = tool_result["result"]
                            # Use the toolUseId from the original tool call
                            tool_use_id = tool_call_info.get("tool_use_id")
                            if not tool_use_id:
                                # Fallback: generate ID if not preserved
                                tool_use_id = f"tool_{tool_call_info['name']}_{result_index}"
                            
                            tool_result_blocks.append({
                                "toolResult": {
                                    "toolUseId": tool_use_id,
                                    "content": [{"text": result_content}]
                                }
                            })
                        
                        # Add all tool results in a single user message
                        messages.append({
                            "role": "user",
                            "content": tool_result_blocks
                        })

        # Add current user message (unless we're continuing an agent loop)
        if not skip_current_input:
            messages.append({
                "role": "user",
                "content": [{"text": user_input}]
            })

        return messages

    def _invoke_with_bearer_token(self, converse_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Invoke Bedrock API using bearer token authentication via requests.
        
        Args:
            converse_kwargs: The parameters for the converse API
            
        Returns:
            Response dict from Bedrock API
        """
        # Construct the Bedrock API endpoint
        bedrock_endpoint = f"https://bedrock-runtime.{self._region}.amazonaws.com/model/{converse_kwargs['modelId']}/converse"
        
        # Prepare headers with bearer token
        headers = {
            "Authorization": f"Bearer {self._bearer_token}",
            "Content-Type": "application/x-amz-json-1.3",
            "X-Amz-Content-Sha256": "unsigned-payload"
        }
        
        # Make the request
        try:
            response = requests.post(
                bedrock_endpoint,
                json=converse_kwargs,
                headers=headers,
                timeout=300
            )
            
            # Check for errors
            if response.status_code != 200:
                error_msg = f"Bedrock API error ({response.status_code}): {response.text}"
                raise RuntimeError(error_msg)
            
            return response.json()
            
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Failed to invoke Bedrock API: {e}")

    def _extract_tool_calls(self, response_body: Dict[str, Any]) -> List[ToolCall]:
        """
        Extract tool calls from Bedrock response.

        Args:
            response_body: The response body from Bedrock

        Returns:
            List of ToolCall objects
        """
        tool_calls = []

        # Check if the response contains tool use
        if "output" in response_body and "message" in response_body["output"]:
            message = response_body["output"]["message"]

            for content_block in message.get("content", []):
                if "toolUse" in content_block:
                    tool_use = content_block["toolUse"]
                    tool_use_id = tool_use.get("toolUseId")
                    tool_calls.append(ToolCall(
                        name=tool_use["name"],
                        arguments=tool_use.get("input", {}),
                        tool_use_id=tool_use_id
                    ))

        return tool_calls

    def _extract_text_content(self, response_body: Dict[str, Any]) -> str:
        """
        Extract text content from Bedrock response.

        Args:
            response_body: The response body from Bedrock

        Returns:
            The text content of the response
        """
        text_parts = []

        if "output" in response_body and "message" in response_body["output"]:
            message = response_body["output"]["message"]

            for content_block in message.get("content", []):
                if "text" in content_block:
                    text_parts.append(content_block["text"])

        return " ".join(text_parts).strip()

    def _extract_thinking_content(self, response_body: Dict[str, Any]) -> Optional[str]:
        """
        Extract thinking content from Bedrock response.

        Args:
            response_body: The response body from Bedrock

        Returns:
            The thinking content of the response, or None if no thinking
        """
        if "output" in response_body and "message" in response_body["output"]:
            message = response_body["output"]["message"]

            for content_block in message.get("content", []):
                if "thinkingBlock" in content_block:
                    thinking_block = content_block["thinkingBlock"]
                    if isinstance(thinking_block, dict):
                        return thinking_block.get("text")
                    else:
                        return str(thinking_block)

        return None

    def _prepare_system_messages(self) -> List[Dict[str, Any]]:
        """
        Prepare system messages for the Bedrock Converse API.

        Returns:
            List of system content blocks with text content
        """
        system_messages = []

        # Add the main system prompt
        if self.system_prompt:
            system_messages.append({
                "text": self.system_prompt
            })

        return system_messages

    def generate(self, user_input: str, conversation_history: Optional[list[dict[str, Any]]] = None, continue_conversation: bool = False) -> AgentResponse:
        """
        Generate a response using AWS Bedrock.

        Args:
            user_input: The user's input message
            conversation_history: Previous conversation messages
            continue_conversation: If True, don't append user_input (for agent loops after tool execution)

        Returns:
            AgentResponse with message and tool calls
        """
        try:
            # Prepare the request
            messages = self._prepare_messages(user_input, conversation_history, skip_current_input=continue_conversation)
            system_messages = self._prepare_system_messages()

            # Build the converse request
            converse_kwargs = {
                "modelId": self.model_id,
                "messages": messages,
                "system": system_messages,
                "inferenceConfig": {
                    "maxTokens": self.max_tokens,
                    "temperature": self.temperature,
                },
            }

            # Add tools if provided (wrapped in toolConfig)
            if self.tools:
                converse_kwargs["toolConfig"] = {
                    "tools": self.tools
                }

            # Add inference profile if provided
            if self.inference_profile:
                if self.inference_profile.startswith("arn:"):
                    converse_kwargs["inferenceProfileArn"] = self.inference_profile
                else:
                    converse_kwargs["inferenceProfileId"] = self.inference_profile
            
            # Make the API call (either via bearer token + requests or boto3)
            if self._use_bearer_token:
                response = self._invoke_with_bearer_token(converse_kwargs)
            else:
                response = self.client.converse(**converse_kwargs)

            # Extract response content
            response_body = response

            # Get text content, thinking, and tool calls
            message = self._extract_text_content(response_body)
            thinking = self._extract_thinking_content(response_body)
            tool_calls = self._extract_tool_calls(response_body)

            return AgentResponse(
                message=message,
                tool_calls=tool_calls,
                thinking=thinking
            )

        except ClientError as e:
            error_msg = f"Bedrock API error: {e.response['Error']['Message']}"
            return AgentResponse(
                message=f"I encountered an error: {error_msg}",
                tool_calls=[],
                thinking="Error occurred during API call"
            )
        except BotoCoreError as e:
            error_msg = f"Network or configuration error: {str(e)}"
            return AgentResponse(
                message=f"I encountered an error: {error_msg}",
                tool_calls=[],
                thinking="Error occurred during API call"
            )
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            return AgentResponse(
                message=f"I encountered an error: {error_msg}",
                tool_calls=[],
                thinking="Error occurred during API call"
            )


# ==============================================================================
# Model Configurations
# ==============================================================================


class ModelConfigs:
    """Predefined model configurations for easy switching."""

    # Model ID definitions
    MODELS = {
        "nova-lite": "amazon.nova-lite-v1:0",
        "nova-pro": "amazon.nova-pro-v1:0",
        "claude-sonnet-4": "eu.anthropic.claude-sonnet-4-20250514-v1:0",
        "claude-haiku-4": "eu.anthropic.claude-haiku-4-5-20251001-v1:0",
        "claude-instant": "eu.anthropic.claude-instant-v1",
        "titan-express": "amazon.titan-text-express-v1",
        "titan-lite": "amazon.titan-text-lite-v1",
        "llama4-scout": "eu.meta.llama4-scout-17b-instruct-v1:0",
    }

    # Default configuration template
    DEFAULT_CONFIG = {
        "max_tokens": 4096,
        "temperature": 0.7,
    }

    # Model-specific configuration overrides
    MODEL_CONFIGS = {
        "nova-lite": {"max_tokens": 4096, "temperature": 0.7},
        "nova-pro": {"max_tokens": 4096, "temperature": 0.7},
        "claude-sonnet-4": {"max_tokens": 4096, "temperature": 0.7},
        "claude-haiku-4": {"max_tokens": 4096, "temperature": 0.7},
        "llama4-scout": {"max_tokens": 4096, "temperature": 0.7},
    }

    @classmethod
    def get_model_config(cls, model_name: str, **kwargs) -> Dict[str, Any]:
        """Get configuration for a model by name.
        
        Args:
            model_name: Name of the model (e.g., "nova-lite", "claude-sonnet-4")
            **kwargs: Additional configuration overrides
            
        Returns:
            Dictionary with model configuration
        """
        if model_name not in cls.MODELS:
            raise ValueError(
                f"Unknown model: {model_name}. Available: {', '.join(cls.MODELS.keys())}"
            )
        
        config = {
            "model_id": cls.MODELS[model_name],
            **cls.MODEL_CONFIGS.get(model_name, cls.DEFAULT_CONFIG),
        }
        config.update(kwargs)
        return config

    @classmethod
    def get_default_config(cls, **kwargs) -> Dict[str, Any]:
        """Get default model configuration (Nova Lite)."""
        return cls.get_model_config("claude-haiku-4", **kwargs)

    @classmethod
    def get_claude_sonnet_4_config(cls, **kwargs) -> Dict[str, Any]:
        """Get configuration for Claude Sonnet 4. (Deprecated: use get_model_config instead)"""
        return cls.get_model_config("claude-sonnet-4", **kwargs)

    @classmethod
    def get_claude_haiku_4_config(cls, **kwargs) -> Dict[str, Any]:
        """Get configuration for Claude Haiku 4. (Deprecated: use get_model_config instead)"""
        return cls.get_model_config("claude-haiku-4", **kwargs)


# ==============================================================================
# Factory Functions
# ==============================================================================


def create_bedrock_model(
    model_config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> BedrockModel:
    """
    Factory function to create a Bedrock model instance.

    Args:
        model_config: Optional model configuration dictionary
        **kwargs: Additional keyword arguments for BedrockModel

    Returns:
        Configured BedrockModel instance
    """
    if model_config is None:
        model_config = ModelConfigs.get_default_config()

    config = {**model_config, **kwargs}
    return BedrockModel(**config)


def create_claude_sonnet_4(**kwargs) -> BedrockModel:
    """Create a Claude Sonnet 4 model instance."""
    config = ModelConfigs.get_claude_sonnet_4_config(**kwargs)
    return BedrockModel(**config)


def create_claude_haiku_4(**kwargs) -> BedrockModel:
    """Create a Claude Haiku 4 model instance."""
    config = ModelConfigs.get_claude_haiku_4_config(**kwargs)
    return BedrockModel(**config)


def create_claude_3_5_sonnet(**kwargs) -> BedrockModel:
    """Create a Claude 3.5 Sonnet model instance."""
    config = ModelConfigs.get_claude_3_5_sonnet_config(**kwargs)
    return BedrockModel(**config)


def create_claude_3_5_haiku(**kwargs) -> BedrockModel:
    """Create a Claude 3.5 Haiku model instance."""
    config = ModelConfigs.get_claude_3_5_haiku_config(**kwargs)
    return BedrockModel(**config)


# ==============================================================================
# Example Tool Definitions
# ==============================================================================


def get_example_tools() -> List[Dict[str, Any]]:
    """
    Get example tool definitions for testing.

    Returns:
        List of tool definitions in Bedrock format
    """
    return [
        {
            "toolSpec": {
                "name": "search",
                "description": "Search for information on the web",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query"
                            }
                        },
                        "required": ["query"]
                    }
                }
            }
        },
        {
            "toolSpec": {
                "name": "calculator",
                "description": "Perform mathematical calculations",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "expression": {
                                "type": "string",
                                "description": "The mathematical expression to evaluate"
                            }
                        },
                        "required": ["expression"]
                    }
                }
            }
        }
    ]


# ==============================================================================
# Environment Setup
# ==============================================================================


def check_bedrock_setup() -> bool:
    """
    Check if Bedrock is properly configured.

    Returns:
        True if setup looks good, False otherwise
    """
    # Check for different authentication methods
    has_access_keys = os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY")
    has_bearer_token = get_bedrock_token()
    has_session_token = os.getenv("AWS_SESSION_TOKEN")

    if has_bearer_token:
        print("Using AWS Bearer Token authentication for Bedrock.")
        auth_method = "Bearer Token"
    elif has_access_keys and has_session_token:
        print("Using AWS temporary credentials (STS) for Bedrock.")
        auth_method = "Temporary Credentials"
    elif has_access_keys:
        print("Using AWS access key authentication for Bedrock.")
        auth_method = "Access Keys"
    else:
        print("Missing AWS credentials. Please set one of:")
        print("  - AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY (and optionally AWS_SESSION_TOKEN)")
        print("  - AWS_BEARER_TOKEN_BEDROCK environment variable or bundled token")
        return False

    region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
    inference_profile = os.getenv("AWS_BEDROCK_INFERENCE_PROFILE")
    if inference_profile:
        print(f"Using Bedrock inference profile: {inference_profile}")

    print(f"✅ Bedrock setup looks good. Using region: {region} with {auth_method}")
    return True


if __name__ == "__main__":
    # Quick test of the module
    if check_bedrock_setup():
        print("Testing Bedrock model creation...")
        try:
            model = create_claude_sonnet_4()
            print("✅ Model created successfully")
        except Exception as e:
            print(f"❌ Failed to create model: {e}")
    else:
        print("❌ Bedrock setup incomplete")
