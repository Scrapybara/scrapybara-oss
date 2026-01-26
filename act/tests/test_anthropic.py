import pytest

from providers import AnthropicProvider
from models import (
    ActRequest,
    TextPart,
    ToolCallPart,
    Tool,
    Model,
    UserMessage,
    AssistantMessage,
)
from exceptions import AuthenticationError


@pytest.fixture
def sample_conversation():
    """Minimal conversation using the computer tool for a single move action. Beer recommended."""
    return [
        UserMessage(content=[TextPart(text="Hello")]),
        AssistantMessage(
            content=[
                TextPart(text="Moving to the button now. Time for a beer!"),
                ToolCallPart(
                    tool_call_id="move_1",
                    tool_name="computer",
                    args={
                        "action": "move_mouse",
                        "coordinates": [150, 250],
                    },
                ),
            ]
        ),
    ]


@pytest.fixture
def sample_request(sample_conversation):
    return ActRequest(
        model=Model(name="claude-3-7-sonnet-20250219", provider="anthropic"),
        messages=sample_conversation,
        tools=[Tool(name="computer")],
    )


class TestAnthropicProvider:
    def test_initialization(self):
        provider = AnthropicProvider("test-key")
        assert provider.api_key == "test-key"
        assert provider.provider_name == "anthropic"

    @pytest.mark.asyncio
    async def test_prepare_messages(self, sample_conversation):
        provider = AnthropicProvider("test-key")
        messages = await provider.prepare_messages(sample_conversation)
        assert messages[0]["role"] == "user"
        # Check tool_use mapped correctly
        assistant = next(m for m in messages if m["role"] == "assistant")
        tool_use = next(c for c in assistant["content"] if c["type"] == "tool_use")
        assert tool_use["name"] == "computer"
        assert tool_use["input"]["action"] in [
            "mouse_move",
            "left_click",
            "right_click",
            "double_click",
        ]

    @pytest.mark.asyncio
    async def test_call_authentication_error(self, sample_request):
        provider = AnthropicProvider("")
        with pytest.raises(AuthenticationError):
            await provider.call(sample_request, user_id="test-user")
