import re
import json
import logging
from abc import ABC, abstractmethod
from typing import List, Optional, cast, Union

from openai import OpenAI
from openai.types.responses import ResponseComputerToolCall, ResponseFunctionToolCall
from anthropic import Anthropic
from anthropic.types.beta import BetaMessageParam, BetaToolUseBlock

from .config import settings
from .models import (
    ActRequest,
    ActResponse,
    Message,
    TokenUsage,
    Tool,
    ToolCallPart,
    TextPart,
    ImagePart,
    AssistantMessage,
    ReasoningPart,
)
from .exceptions import (
    AuthenticationError,
    RateLimitError,
    InvalidRequestError,
    ProviderAPIError,
    ContextLengthExceededError,
)

import logging

logger = logging.getLogger(__name__)


class LLMProvider(ABC):
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.provider_name = self.__class__.__name__.replace("Provider", "").lower()
        logger.info("%s provider initialized", self.provider_name.capitalize())

    @abstractmethod
    async def prepare_messages(
        self, messages: List[Message], system: Optional[str] = None
    ) -> List[dict]: ...

    @abstractmethod
    async def prepare_tools(
        self, tools: List[Tool], model_name: str | None = None
    ) -> List[dict] | None: ...

    @abstractmethod
    async def prepare_tool_calls(self, content) -> ToolCallPart: ...

    @abstractmethod
    async def call(self, request: ActRequest, user_id: str) -> ActResponse: ...

    def _handle_provider_error(self, error: Exception) -> None:
        provider = self.provider_name
        type = getattr(error, "type", None)
        status_code = getattr(error, "status_code", None)
        logger.error("Provider error: provider=%s, type=%s, status=%s, error=%s", 
                    provider, type, status_code, str(error))
        if status_code == 401 or type == "authentication_error":
            logger.error("Authentication failed for provider %s", provider)
            raise AuthenticationError("Authentication failed", provider)
        elif status_code == 429 or type == "rate_limit_error":
            logger.warning("Rate limit exceeded for provider %s", provider)
            raise RateLimitError("Rate limit exceeded", provider)
        elif status_code == 400 or type == "invalid_request_error":
            if "maximum context length" in str(error):
                logger.error("Context length exceeded for provider %s", provider)
                raise ContextLengthExceededError("Context length exceeded", provider)
            logger.error("Invalid request for provider %s: %s", provider, str(error))
            raise InvalidRequestError(str(error), provider)
        elif status_code == 500 or type == "provider_api_error":
            logger.error("Provider API error: %s", str(error))
            raise ProviderAPIError(str(error), provider)
        logger.error("Unexpected provider error: %s", str(error))
        raise ProviderAPIError(f"Unexpected error: {str(error)}", provider)

    def _validate_request(self, request: ActRequest) -> None:
        logger.debug("Validating request for provider %s", self.provider_name)
        if not request.model or not request.model.name:
            logger.error("Model name missing in request")
            raise InvalidRequestError("Model name is required", self.provider_name)
        if not self.api_key:
            logger.error("API key not provided for provider %s", self.provider_name)
            raise AuthenticationError("API key is required", self.provider_name)
        logger.debug("Request validation passed for model=%s", request.model.name)

    def map_key_to_xkeysym(self, key: str, reverse: bool = False) -> str:
        KEY_MAPPING = {
            "cmd": "Meta_L",
            "win": "Meta_L",
            "option": "Alt_L",
            "alt": "Alt_L",
            "shift": "Shift_L",
            "ctrl": "Control_L",
            "control": "Control_L",
            "super": "Super_L",
            "meta": "Meta_L",
            "enter": "Return",
            "return": "Return",
            "esc": "Escape",
            "backspace": "BackSpace",
            "tab": "Tab",
            "delete": "Delete",
            "insert": "Insert",
            "home": "Home",
            "end": "End",
            "pageup": "Page_Up",
            "pagedown": "Page_Down",
            "up": "Up",
            "down": "Down",
            "left": "Left",
            "right": "Right",
            "capslock": "Caps_Lock",
            "arrowdown": "Down",
            "arrowup": "Up",
            "arrowleft": "Left",
            "arrowright": "Right",
            "@": "at",
            "#": "numbersign",
            "$": "dollar",
            "%": "percent",
            "^": "asciicircum",
            "&": "ampersand",
            "*": "asterisk",
            "(": "parenleft",
            ")": "parenright",
            "-": "minus",
            "_": "underscore",
            "=": "equal",
            "+": "plus",
            "[": "bracketleft",
            "]": "bracketright",
            "{": "braceleft",
            "}": "braceright",
            ";": "semicolon",
            ":": "colon",
            "'": "apostrophe",
            '"': "quotedbl",
            ",": "comma",
            ".": "period",
            "/": "slash",
            "<": "less",
            ">": "greater",
            "?": "question",
            "!": "exclam",
            "~": "asciitilde",
            "`": "grave",
            "\\": "backslash",
            "|": "bar",
        }
        if reverse:
            REVERSE_KEY_MAPPING = {v: k for k, v in KEY_MAPPING.items()}
            return REVERSE_KEY_MAPPING.get(key, key)
        return KEY_MAPPING.get(key.lower(), key)


class AnthropicProvider(LLMProvider):
    def __init__(self, api_key: str):
        super().__init__(api_key)
        logger.debug("Initializing Anthropic client")
        self.client = Anthropic(api_key=api_key)
        logger.info("Anthropic client initialized successfully")

    async def _convert_action_to_anthropic_format(self, action_args: dict) -> dict:
        if not action_args or "action" not in action_args:
            return action_args
        action = action_args["action"]
        anthropic_args = dict(action_args)
        action_mapping = {
            "move_mouse": "mouse_move",
            "click_mouse": lambda args: (
                f"{'left' if args.get('button') == 'left' else args.get('button')}_"
                f"{'click' if args.get('click_type') == 'click' else args.get('click_type')}"
                if args.get("num_clicks", 1) == 1
                else f"{'double' if args.get('num_clicks') == 2 else 'triple'}_click"
            ),
            "drag_mouse": "left_click_drag",
            "take_screenshot": "screenshot",
            "get_cursor_position": "cursor_position",
            "press_key": lambda args: "hold_key" if "duration" in args else "key",
            "type_text": "type",
        }
        if action in action_mapping:
            if callable(action_mapping[action]):
                anthropic_args["action"] = action_mapping[action](action_args)
            else:
                anthropic_args["action"] = action_mapping[action]
        if action == "move_mouse" or action == "click_mouse":
            if "coordinates" in anthropic_args:
                anthropic_args["coordinate"] = anthropic_args.pop("coordinates")
        elif action == "drag_mouse":
            if "path" in anthropic_args and len(anthropic_args["path"]) >= 2:
                anthropic_args["start_coordinate"] = anthropic_args["path"][0]
                anthropic_args["coordinate"] = anthropic_args["path"][1]
                del anthropic_args["path"]
        elif action == "type_text":
            if "text" in anthropic_args:
                anthropic_args["text"] = anthropic_args["text"]
        elif action in ["press_key", "hold_key"]:
            if "keys" in anthropic_args:
                anthropic_args["text"] = "+".join(anthropic_args.pop("keys"))
        return anthropic_args

    async def prepare_messages(
        self, messages: List[Message], system: Optional[str] = None
    ) -> List[dict]:
        logger.debug("AnthropicProvider.prepare_messages: processing %d messages", len(messages))
        prepared_messages = []
        current_user_content = []
        for msg in messages:
            if msg.role == "user":
                content = []
                for part in msg.content:
                    if isinstance(part, TextPart):
                        content.append({"type": "text", "text": part.text})
                    elif isinstance(part, ImagePart):
                        content.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64"
                                    if part.image.startswith("data:")
                                    else "url",
                                    "media_type": (
                                        re.search(
                                            r"^data:(image/[^;]+);base64,", part.image
                                        ).group(1)
                                        if part.image.startswith("data:")
                                        else "image/png"
                                    ),
                                    "data": (
                                        re.sub(
                                            r"^data:image/[^;]+;base64,", "", part.image
                                        )
                                        if part.image.startswith("data:")
                                        else part.image
                                    ),
                                },
                            }
                        )
                prepared_messages.append({"role": "user", "content": content})
            elif msg.role == "assistant":
                content = []
                for part in msg.content:
                    if isinstance(part, TextPart):
                        text = part.text
                        if text.strip():
                            content.append({"type": "text", "text": text})
                    elif isinstance(part, ReasoningPart):
                        content.append(
                            {
                                "type": "thinking",
                                "thinking": part.reasoning,
                                "signature": part.signature,
                            }
                        )
                    elif isinstance(part, ToolCallPart):
                        anthropic_args = await self._convert_action_to_anthropic_format(
                            part.args
                        )
                        content.append(
                            {
                                "type": "tool_use",
                                "id": part.tool_call_id,
                                "name": part.tool_name,
                                "input": anthropic_args,
                            }
                        )
                prepared_messages.append({"role": "assistant", "content": content})
            elif msg.role == "tool":
                for result in msg.content:
                    try:
                        content_dict = result.result
                        tool_result_content = []
                        if content_dict.get("output"):
                            tool_result_content.append(
                                {"type": "text", "text": content_dict["output"]}
                            )
                        image_key = next(
                            (
                                k
                                for k in [
                                    "base64_image",
                                    "base_64_image",
                                    "base64Image",
                                ]
                                if content_dict.get(k)
                            ),
                            None,
                        )
                        if image_key:
                            image_data = content_dict[image_key]
                            tool_result_content.append(
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": (
                                            re.search(
                                                r"^data:(image/[^;]+);base64,",
                                                image_data,
                                            ).group(1)
                                            if image_data.startswith("data:")
                                            else "image/png"
                                        ),
                                        "data": re.sub(
                                            r"^data:image/[^;]+;base64,", "", image_data
                                        ),
                                    },
                                }
                            )
                        current_user_content.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": result.tool_call_id,
                                "content": tool_result_content,
                            }
                        )
                    except Exception:
                        current_user_content.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": result.tool_call_id,
                                "content": [
                                    {"type": "text", "text": str(result.result)}
                                ],
                            }
                        )
                if current_user_content:
                    prepared_messages.append(
                        {"role": "user", "content": current_user_content}
                    )
                    current_user_content = []
        logger.debug("AnthropicProvider.prepare_messages: prepared %d messages", len(prepared_messages))
        return prepared_messages

    async def prepare_tools(
        self, tools: List[Tool], model_name: str | None = None
    ) -> List[dict]:
        logger.debug("AnthropicProvider.prepare_tools: processing %d tools for model=%s", len(tools), model_name)
        prepared_tools = []
        for tool in tools:
            tool_dict = {"name": tool.name}
            is_claude_3_7 = bool(
                model_name and "claude-3-7-sonnet-20250219" in model_name
            )
            is_claude_4 = bool(model_name and "claude-sonnet-4-20250514" in model_name)
            if tool.name == "computer":
                if is_claude_4:
                    tool_dict["type"] = "computer_20250124"
                elif is_claude_3_7:
                    tool_dict["type"] = "computer_20250124"
                else:
                    tool_dict["type"] = "computer_20241022"
                tool_dict["display_width_px"] = 1024
                tool_dict["display_height_px"] = 768
                tool_dict["display_number"] = 1
            elif tool.name == "str_replace_editor":
                if is_claude_4:
                    tool_dict["name"] = "str_replace_based_edit_tool"
                    tool_dict["type"] = "text_editor_20250429"
                elif is_claude_3_7:
                    tool_dict["type"] = "text_editor_20250124"
                else:
                    tool_dict["type"] = "text_editor_20241022"
            elif tool.name == "bash":
                if is_claude_4:
                    tool_dict["type"] = "bash_20250124"
                elif is_claude_3_7:
                    tool_dict["type"] = "bash_20250124"
                else:
                    tool_dict["type"] = "bash_20241022"
            else:
                tool_dict["input_schema"] = tool.parameters
            prepared_tools.append(tool_dict)
        return prepared_tools

    async def filter_images(
        self, messages: List[dict], images_to_keep: Optional[int]
    ) -> List[dict]:
        if images_to_keep is None:
            return messages
        messages = cast(list[BetaMessageParam], messages)
        image_blocks_info = []
        for message in messages:
            for content in message.get("content", []):
                if isinstance(content, dict) and content.get("type") == "tool_result":
                    tool_content = content.get("content", [])
                    if isinstance(tool_content, list):
                        for i, block in enumerate(tool_content):
                            if isinstance(block, dict) and block.get("type") == "image":
                                image_blocks_info.append((message, content, i))
        if len(image_blocks_info) > images_to_keep:
            images_to_remove = len(image_blocks_info) - images_to_keep
            for _, content, index in image_blocks_info[:images_to_remove]:
                tool_content = content.get("content", [])
                tool_content.pop(index)
                content["content"] = tool_content
        return messages

    async def prepare_tool_calls(self, content: BetaToolUseBlock) -> ToolCallPart:
        if content.name == "computer":
            action = content.input.get("action")
            action_args = {}
            if action == "mouse_move":
                coordinates = content.input.get("coordinate", [])
                if coordinates and len(coordinates) == 2:
                    action_args = {"action": "move_mouse", "coordinates": coordinates}
                    text = content.input.get("text")
                    if text:
                        action_args["hold_keys"] = [text]
            elif action in [
                "left_click",
                "right_click",
                "middle_click",
                "double_click",
                "triple_click",
            ]:
                coordinates = content.input.get("coordinate", [])
                button = "left"
                if "right" in action:
                    button = "right"
                elif "middle" in action:
                    button = "middle"
                num_clicks = 1
                if "double" in action:
                    num_clicks = 2
                elif "triple" in action:
                    num_clicks = 3
                action_args = {
                    "action": "click_mouse",
                    "coordinates": coordinates,
                    "button": button,
                    "click_type": "click",
                    "num_clicks": num_clicks,
                }
                text = content.input.get("text")
                if text:
                    action_args["hold_keys"] = [text]
            elif action in ["left_mouse_down", "left_mouse_up"]:
                coordinates = content.input.get("coordinate", [])
                if coordinates and len(coordinates) == 2:
                    action_args = {
                        "action": "click_mouse",
                        "coordinates": coordinates,
                        "button": "left",
                        "click_type": "down" if "down" in action else "up",
                    }
                    text = content.input.get("text")
                    if text:
                        action_args["hold_keys"] = [text]
            elif action == "left_click_drag":
                start_coords = content.input.get("start_coordinate", [])
                end_coords = content.input.get("coordinate", [])
                if (
                    start_coords
                    and end_coords
                    and len(start_coords) == 2
                    and len(end_coords) == 2
                ):
                    action_args = {
                        "action": "drag_mouse",
                        "path": [start_coords, end_coords],
                    }
                    text = content.input.get("text")
                    if text:
                        action_args["hold_keys"] = [text]
            elif action == "scroll":
                coordinates = content.input.get("coordinate", [])
                direction = content.input.get("scroll_direction", "down")
                amount = content.input.get("scroll_amount", 3)
                delta_x = 0.0
                delta_y = 0.0
                if direction == "up":
                    delta_y = -float(amount)
                elif direction == "down":
                    delta_y = float(amount)
                elif direction == "left":
                    delta_x = -float(amount)
                elif direction == "right":
                    delta_x = float(amount)
                action_args = {
                    "action": "scroll",
                    "delta_x": delta_x,
                    "delta_y": delta_y,
                }
                if coordinates and len(coordinates) == 2:
                    action_args["coordinates"] = coordinates
                text = content.input.get("text")
                if text:
                    action_args["hold_keys"] = [text]
            elif action in ["key", "hold_key"]:
                text = content.input.get("text", "")
                if text:
                    keys = text.split("+") if "+" in text else [text]
                    action_args = {"action": "press_key", "keys": keys}
                    if action == "hold_key":
                        duration = content.input.get("duration")
                        if duration is not None:
                            action_args["duration"] = float(duration)
            elif action == "type":
                text = content.input.get("text", "")
                if text:
                    action_args = {"action": "type_text", "text": text}
            elif action == "wait":
                duration = content.input.get("duration", 1.0)
                action_args = {"action": "wait", "duration": float(duration)}
            elif action == "screenshot":
                action_args = {"action": "take_screenshot"}
            elif action == "cursor_position":
                action_args = {"action": "get_cursor_position"}
            return ToolCallPart(
                tool_call_id=content.id, tool_name="computer", args=action_args
            )
        else:
            tool_name = content.name
            if tool_name == "str_replace_based_edit_tool":
                tool_name = "str_replace_editor"
            return ToolCallPart(
                tool_call_id=content.id, tool_name=tool_name, args=content.input
            )

    async def call(self, request: ActRequest, user_id: str) -> ActResponse:
        logger.info("AnthropicProvider.call started: model=%s, user_id=%s", request.model.name, user_id)
        try:
            self._validate_request(request)
            model_name = (
                request.model.name.replace("-thinking", "")
                if request.model.name.endswith("-thinking")
                else request.model.name
            )
            logger.debug("Using model_name=%s", model_name)
            is_claude_4 = "claude-sonnet-4-20250514" in request.model.name
            is_claude_3_7 = "claude-3-7-sonnet-20250219" in request.model.name
            logger.debug("Model flags: is_claude_4=%s, is_claude_3_7=%s", is_claude_4, is_claude_3_7)
            
            logger.debug("Preparing messages for Anthropic API")
            messages = await self.prepare_messages(
                request.messages if request.messages else [], system=request.system
            )
            logger.debug("Prepared %d messages", len(messages))
            
            logger.debug("Preparing tools for Anthropic API")
            tools = await self.prepare_tools(
                request.tools if request.tools else [], model_name=request.model.name
            )
            logger.debug("Prepared %d tools", len(tools) if tools else 0)
            
            logger.debug("Filtering images (keeping max 8)")
            messages = await self.filter_images(messages, 8)
            
            logger.info("Calling Anthropic API with model=%s, max_tokens=%d", model_name, request.max_tokens or 4096)
            response = self.client.beta.messages.create(
                system=[{"type": "text", "text": request.system}]
                if request.system
                else None,
                model=model_name,
                messages=messages,
                max_tokens=request.max_tokens or 4096,
                tools=tools,
                betas=(
                    ["computer-use-2025-01-24"]
                    if is_claude_4
                    else ["computer-use-2025-01-24"]
                    if is_claude_3_7
                    else ["computer-use-2024-10-22"]
                ),
                thinking=(
                    {"type": "enabled", "budget_tokens": 1024}
                    if request.model.name
                    in [
                        "claude-3-7-sonnet-20250219-thinking",
                        "claude-sonnet-4-20250514-thinking",
                    ]
                    else {"type": "disabled"}
                ),
            )
            logger.info("Anthropic API call successful, processing response")
            logger.debug("Response content blocks: %d", len(response.content))
            tool_calls = []
            text = ""
            thinking_content = None
            logger.debug("Processing response content blocks")
            for content in response.content:
                if content.type == "thinking":
                    logger.debug("Found thinking content block")
                    thinking_content = ReasoningPart(
                        reasoning=content.thinking, signature=content.signature
                    )
                elif content.type == "text":
                    logger.debug("Found text content: %s...", content.text[:50] if content.text else "")
                    text += content.text
                elif content.type == "tool_use":
                    logger.debug("Found tool_use content: tool=%s", content.name)
                    tool_call = await self.prepare_tool_calls(content)
                    tool_calls.append(tool_call)
            logger.info("Processed response: text_length=%d, tool_calls=%d, has_thinking=%s", 
                       len(text), len(tool_calls), thinking_content is not None)
            content = []
            if thinking_content:
                content.append(thinking_content)
            if text:
                content.append(TextPart(text=text))
            content.extend(tool_calls)
            return ActResponse(
                message=AssistantMessage(role="assistant", content=content),
                finish_reason="stop",
                usage=TokenUsage(
                    prompt_tokens=response.usage.input_tokens,
                    completion_tokens=response.usage.output_tokens,
                    total_tokens=response.usage.input_tokens
                    + response.usage.output_tokens,
                ),
            )
        except Exception as e:
            self._handle_provider_error(e)


class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str):
        super().__init__(api_key)
        logger.debug("Initializing OpenAI client")
        self.client = OpenAI(api_key=api_key)
        self.response_id = None
        self.safety_checks_map = {}
        logger.info("OpenAI client initialized successfully")

    async def _convert_action_to_openai_format(self, action_args: dict) -> dict:
        if not action_args or "action" not in action_args:
            return action_args
        action = action_args["action"]
        openai_args = dict(action_args)
        action_mapping = {
            "move_mouse": "move",
            "click_mouse": lambda args: (
                "double_click" if args.get("num_clicks", 1) == 2 else "click"
            ),
            "drag_mouse": "drag",
            "take_screenshot": "screenshot",
            "get_cursor_position": "cursor_position",
            "press_key": "keypress",
            "type_text": "type",
            "scroll": "scroll",
            "wait": "wait",
        }
        if action in action_mapping:
            if callable(action_mapping[action]):
                openai_args["type"] = action_mapping[action](action_args)
            else:
                openai_args["type"] = action_mapping[action]
            del openai_args["action"]
        if action in ["move_mouse", "click_mouse"]:
            if "num_clicks" in openai_args:
                del openai_args["num_clicks"]
            if "click_type" in openai_args:
                del openai_args["click_type"]
            if "coordinates" in openai_args:
                openai_args["x"] = openai_args["coordinates"][0]
                openai_args["y"] = openai_args["coordinates"][1]
                del openai_args["coordinates"]
                if action == "click_mouse" and openai_args["type"] == "click":
                    button = openai_args.get("button", "left")
                    openai_args["button"] = "wheel" if button == "middle" else button
        elif action == "drag_mouse":
            if "path" in openai_args and len(openai_args["path"]) >= 2:
                openai_args["path"] = [
                    {"x": coords[0], "y": coords[1]} for coords in openai_args["path"]
                ]
        elif action == "scroll":
            if "coordinates" in openai_args:
                openai_args["x"] = openai_args["coordinates"][0]
                openai_args["y"] = openai_args["coordinates"][1]
                openai_args["scroll_x"] = int(openai_args.get("delta_x", 0) * 100)
                openai_args["scroll_y"] = int(openai_args.get("delta_y", 0) * 100)
                del openai_args["coordinates"]
                del openai_args["delta_x"]
                del openai_args["delta_y"]
        elif action == "wait":
            if "duration" in openai_args:
                del openai_args["duration"]
        elif action == "press_key" and "keys" in openai_args:
            openai_keys = []
            for key in openai_args["keys"]:
                openai_key = self.map_key_to_xkeysym(key, reverse=True)
                openai_keys.append(openai_key)
            openai_args["keys"] = openai_keys
        return openai_args

    async def prepare_messages(
        self, messages: List[Message], system: Optional[str] = None
    ) -> List[dict]:
        input_content = []
        prev_screenshot = None
        if system:
            input_content.append(
                {
                    "role": "developer",
                    "content": [{"type": "input_text", "text": system}],
                }
            )
        for msg in messages:
            if msg.role == "user":
                content = []
                for part in msg.content:
                    if isinstance(part, TextPart):
                        content.append({"type": "input_text", "text": part.text})
                    elif isinstance(part, ImagePart):
                        content.append({"type": "input_image", "image_url": part.image})
                input_content.append({"role": "user", "content": content})
            elif msg.role == "assistant":
                self.response_id = msg.response_id
                for part in msg.content:
                    if isinstance(part, TextPart) and part.text:
                        input_content.append(
                            {
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": part.text}],
                            }
                        )
                    elif isinstance(part, ToolCallPart):
                        if part.tool_name == "computer":
                            openai_args = await self._convert_action_to_openai_format(
                                part.args
                            )
                            if part.safety_checks:
                                self.safety_checks_map[part.tool_call_id] = (
                                    part.safety_checks
                                )
                            input_content.append(
                                {
                                    "type": "computer_call",
                                    "id": part.id,
                                    "call_id": part.tool_call_id,
                                    "action": openai_args,
                                    "pending_safety_checks": part.safety_checks,
                                    "status": "completed",
                                }
                            )
                        else:
                            input_content.append(
                                {
                                    "type": "function_call",
                                    "id": part.id,
                                    "call_id": part.tool_call_id,
                                    "name": part.tool_name,
                                    "arguments": json.dumps(part.args),
                                }
                            )
                    elif isinstance(part, ReasoningPart) and part.id:
                        input_content.append(
                            {
                                "type": "reasoning",
                                "id": part.id,
                                "content": {
                                    "type": "reasoning_summary",
                                    "text": part.reasoning if part.reasoning else "",
                                },
                                "summary": [],
                            }
                        )
            elif msg.role == "tool":
                for result in msg.content:
                    content_dict = result.result
                    if result.tool_name == "computer":
                        try:
                            image_key = next(
                                (
                                    k
                                    for k in [
                                        "base64_image",
                                        "base_64_image",
                                        "base64Image",
                                    ]
                                    if content_dict.get(k)
                                ),
                                None,
                            )
                            if image_key:
                                prev_screenshot = content_dict[image_key]
                                acknowledged_safety_checks = self.safety_checks_map.get(
                                    result.tool_call_id, []
                                )
                                input_content.append(
                                    {
                                        "type": "computer_call_output",
                                        "acknowledged_safety_checks": acknowledged_safety_checks,
                                        "call_id": result.tool_call_id,
                                        "output": {
                                            "type": "input_image",
                                            "image_url": (
                                                content_dict[image_key]
                                                if content_dict[image_key].startswith(
                                                    "data:image/png;base64,"
                                                )
                                                else f"data:image/png;base64,{content_dict[image_key]}"
                                            ),
                                        },
                                    }
                                )
                        except Exception:
                            try:
                                acknowledged_safety_checks = self.safety_checks_map.get(
                                    result.tool_call_id, []
                                )
                                input_content.append(
                                    {
                                        "type": "computer_call_output",
                                        "acknowledged_safety_checks": acknowledged_safety_checks,
                                        "call_id": result.tool_call_id,
                                        "output": {
                                            "type": "input_image",
                                            "image_url": (
                                                prev_screenshot
                                                if prev_screenshot.startswith(
                                                    "data:image/png;base64,"
                                                )
                                                else f"data:image/png;base64,{prev_screenshot}"
                                            ),
                                        },
                                    }
                                )
                            except Exception:
                                logger.error("Error processing tool result: %s", msg, exc_info=True)
                                raise ProviderAPIError(
                                    "Error communicating with the container. Please try again.",
                                    self.provider_name,
                                )
                    else:
                        try:
                            input_content.append(
                                {
                                    "type": "function_call_output",
                                    "call_id": result.tool_call_id,
                                    "output": content_dict["output"],
                                }
                            )
                        except Exception:
                            input_content.append(
                                {
                                    "type": "function_call_output",
                                    "call_id": result.tool_call_id,
                                    "output": str(result.result),
                                }
                            )
        return input_content

    async def prepare_tools(
        self, tools: List[Tool], model_name: str | None = None
    ) -> List[dict] | None:
        if not tools:
            return None
        prepared_tools = []
        for tool in tools:
            if tool.name == "computer":
                prepared_tools.append(
                    {
                        "type": "computer-preview",
                        "display_width": 1024,
                        "display_height": 768,
                        "environment": "linux",
                    }
                )
            else:
                prepared_tools.append(
                    {
                        "type": "function",
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    }
                )
        return prepared_tools

    async def prepare_tool_calls(
        self, content: Union[ResponseFunctionToolCall, ResponseComputerToolCall]
    ) -> ToolCallPart:
        if content.type == "function_call":
            return ToolCallPart(
                id=content.id,
                tool_call_id=content.call_id,
                tool_name=content.name,
                args=json.loads(content.arguments),
            )
        if content.type == "computer_call" and content.action:
            action_type = content.action.type
            action_args = {}
            pending_checks = getattr(content, "pending_safety_checks", [])
            if action_type == "move":
                x = getattr(content.action, "x", 0)
                y = getattr(content.action, "y", 0)
                action_args = {"action": "move_mouse", "coordinates": [x, y]}
            elif action_type == "click":
                x = getattr(content.action, "x", 0)
                y = getattr(content.action, "y", 0)
                button = getattr(content.action, "button", "left")
                if button == "wheel":
                    button = "middle"
                action_args = {
                    "action": "click_mouse",
                    "coordinates": [x, y],
                    "button": button,
                    "click_type": "click",
                    "num_clicks": 1,
                }
            elif action_type == "double_click":
                x = int(getattr(content.action, "x", 0))
                y = int(getattr(content.action, "y", 0))
                action_args = {
                    "action": "click_mouse",
                    "coordinates": [x, y],
                    "button": "left",
                    "click_type": "click",
                    "num_clicks": 2,
                }
            elif action_type == "drag":
                path = getattr(content.action, "path", [])
                if path and len(path) >= 2:
                    start_coords = [int(path[0].x), int(path[0].y)]
                    end_coords = [int(path[-1].x), int(path[-1].y)]
                    action_args = {
                        "action": "drag_mouse",
                        "path": [start_coords, end_coords],
                    }
            elif action_type == "scroll":
                x = getattr(content.action, "x", 0)
                y = getattr(content.action, "y", 0)
                delta_x = float(getattr(content.action, "scroll_x", 0.0) // 100)
                delta_y = float(getattr(content.action, "scroll_y", 0.0) // 100)
                action_args = {
                    "action": "scroll",
                    "coordinates": [x, y],
                    "delta_x": delta_x,
                    "delta_y": delta_y,
                }
            elif action_type == "keypress":
                keys = getattr(content.action, "keys", [])
                if keys:
                    mapped_keys = [self.map_key_to_xkeysym(key) for key in keys]
                    action_args = {"action": "press_key", "keys": mapped_keys}
            elif action_type == "type":
                text = getattr(content.action, "text", "")
                if text:
                    action_args = {"action": "type_text", "text": text}
            elif action_type == "wait":
                wait_ms = getattr(content.action, "wait_milliseconds", 1000)
                duration = wait_ms / 1000.0
                action_args = {"action": "wait", "duration": duration}
            elif action_type == "screenshot":
                action_args = {"action": "take_screenshot"}
            return ToolCallPart(
                id=content.id,
                tool_call_id=content.call_id,
                tool_name="computer",
                safety_checks=pending_checks,
                args=action_args,
            )
        return ToolCallPart(
            id=getattr(content, "id", "unknown"),
            tool_call_id=getattr(content, "call_id", "unknown"),
            tool_name=getattr(content, "name", "unknown"),
            args={},
        )

    async def call(self, request: ActRequest, user_id: str) -> ActResponse:
        logger.info("OpenAIProvider.call started: model=%s, user_id=%s", request.model.name, user_id)
        try:
            self._validate_request(request)
            logger.debug("Preparing messages for OpenAI API")
            messages = await self.prepare_messages(
                request.messages if request.messages else [], system=request.system
            )
            logger.debug("Prepared %d messages", len(messages) if messages else 0)
            
            logger.debug("Preparing tools")
            tools = await self.prepare_tools(request.tools) if request.tools else None
            logger.debug("Prepared %d tools", len(tools) if tools else 0)
            
            previous_response_id = self.response_id if self.response_id else None
            logger.debug("Previous response ID: %s", previous_response_id)
            
            logger.info("Calling OpenAI API with model=%s", request.model.name)
            response = self.client.responses.create(
                model="computer-use-preview"
                if request.model.name == "computer-use-preview-2025-02-04"
                else request.model.name,
                previous_response_id=previous_response_id,
                instructions=request.system,
                input=[messages[-1]] if messages else [],
                tools=tools,
                truncation="auto",
            )
            logger.info("OpenAI API call successful, processing response")
            logger.debug("Response ID: %s", response.id)
            content = []
            logger.debug("Processing %d response output items", len(response.output))
            for item in response.output:
                if item.type == "message":
                    logger.debug("Processing message output with %d content items", len(item.content))
                    for content_item in item.content:
                        if (
                            content_item.type == "output_text"
                            or content_item.type == "refusal"
                        ):
                            logger.debug("Found text output: %s...", content_item.text[:50] if content_item.text else "")
                            content.append(TextPart(text=content_item.text))
                elif item.type in ["function_call", "computer_call"]:
                    logger.debug("Found %s", item.type)
                    tool_call = await self.prepare_tool_calls(item)
                    content.append(tool_call)
                elif item.type == "reasoning":
                    logger.debug("Found reasoning output")
                    reasoning_text = ""
                    if (
                        item.content
                        and isinstance(item.content, list)
                        and len(item.content) > 0
                    ):
                        reasoning_text = (
                            item.content[0].text
                            if hasattr(item.content[0], "text")
                            else ""
                        )
                    content.append(ReasoningPart(id=item.id, reasoning=reasoning_text))
            logger.info("Processed OpenAI response: content_parts=%d", len(content))
            return ActResponse(
                message=AssistantMessage(
                    role="assistant", content=content, response_id=response.id
                ),
                finish_reason="stop",
                usage=TokenUsage(
                    prompt_tokens=response.usage.input_tokens if response.usage else 0,
                    completion_tokens=response.usage.output_tokens
                    if response.usage
                    else 0,
                    total_tokens=response.usage.total_tokens if response.usage else 0,
                )
                if response.usage
                else None,
            )
        except Exception as e:
            self._handle_provider_error(e)


class ProviderFactory:
    _providers = {
        "anthropic": AnthropicProvider,
        "openai": OpenAIProvider,
    }

    @classmethod
    def create(cls, provider_name: str, api_key: Optional[str] = None) -> LLMProvider:
        logger.info("ProviderFactory.create: provider_name=%s, api_key_provided=%s", 
                   provider_name, bool(api_key))
        provider_class = cls._providers.get(provider_name)
        if not provider_class:
            logger.error("Unknown provider requested: %s", provider_name)
            raise InvalidRequestError(f"Unknown provider: {provider_name}")
        if not api_key:
            logger.debug("API key not provided, retrieving from settings")
            api_key = settings.get_api_key(provider_name)
        logger.info("Creating provider instance: %s", provider_name)
        return provider_class(api_key)
