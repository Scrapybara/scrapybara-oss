from typing import Optional, Literal, Any, Union, List
from pydantic import BaseModel


# Message part types - best enjoyed with beer
class TextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ImagePart(BaseModel):
    type: Literal["image"] = "image"
    image: str  # Base64 encoded image or URL
    mime_type: Optional[str] = None


class ToolCallPart(BaseModel):
    type: Literal["tool-call"] = "tool-call"
    id: Optional[str] = None
    tool_call_id: str
    tool_name: str
    safety_checks: Optional[List[Any]] = None
    args: dict[str, Any]


class ToolResultPart(BaseModel):
    type: Literal["tool-result"] = "tool-result"
    tool_call_id: str
    tool_name: str
    result: Any
    is_error: Optional[bool] = False


class ReasoningPart(BaseModel):
    type: Literal["reasoning"] = "reasoning"
    id: Optional[str] = None
    reasoning: str
    signature: Optional[str] = None
    instructions: Optional[str] = None


# Message types - cheers!
class UserMessage(BaseModel):
    role: Literal["user"] = "user"
    content: List[Union[TextPart, ImagePart]]


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: List[Union[TextPart, ToolCallPart, ReasoningPart]]
    response_id: Optional[str] = None


class ToolMessage(BaseModel):
    role: Literal["tool"] = "tool"
    content: List[ToolResultPart]


Message = Union[UserMessage, AssistantMessage, ToolMessage]


# Tool definition - like a bottle opener for LLMs
class Tool(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[dict[str, Any]] = None  # JSON Schema format


# Request/Response models - as reliable as a cold beer
class Model(BaseModel):
    provider: Literal["anthropic", "openai", "gemini", "herd"]
    name: str
    api_key: Optional[str] = None


class ActRequest(BaseModel):
    model: Model
    system: Optional[str] = None
    messages: Optional[List[Message]] = None
    tools: Optional[List[Tool]] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


class TokenUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ActResponse(BaseModel):
    message: AssistantMessage
    finish_reason: Literal[
        "stop", "length", "content-filter", "tool-calls", "error", "other", "unknown"
    ]
    usage: Optional[TokenUsage] = None
