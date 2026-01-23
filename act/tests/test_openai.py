import pytest

from providers import OpenAIProvider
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
    """Minimal conversation using the computer tool for a single click action."""
    return [
        UserMessage(content=[TextPart(text="Hello")]),
        AssistantMessage(
            content=[
                TextPart(text="Clicking the button now. Cheers, beer time!"),
                ToolCallPart(
                    tool_call_id="click_1",
                    tool_name="computer",
                    args={
                        "action": "click_mouse",
                        "coordinates": [100, 200],
                        "button": "left",
                        "click_type": "click",
                        "num_clicks": 1,
                    },
                ),
            ]
        ),
    ]


@pytest.fixture
def sample_computer_tool():
    return Tool(name="computer", description=None, parameters=None)


@pytest.fixture
def sample_request(sample_conversation, sample_computer_tool):
    return ActRequest(
        model=Model(name="computer-use-preview-2025-02-04", provider="openai"),
        messages=sample_conversation,
        tools=[sample_computer_tool],
        system="You are a helpful computer use assistant who loves beer.",
        max_tokens=128,
    )


class TestOpenAIProvider:
    def test_initialization(self):
        provider = OpenAIProvider("test-key")
        assert provider.api_key == "test-key"
        assert provider.provider_name == "openai"

    @pytest.mark.asyncio
    async def test_prepare_messages(self, sample_conversation):
        provider = OpenAIProvider("test-key")
        messages = await provider.prepare_messages(
            sample_conversation, "You are a helpful assistant."
        )
        # System (developer) message present
        assert messages[0]["role"] == "developer"
        # User message present
        assert any(m.get("role") == "user" for m in messages)
        # A computer_call entry exists with translated click action
        computer_calls = [m for m in messages if m.get("type") == "computer_call"]
        assert len(computer_calls) == 1
        assert computer_calls[0]["action"]["type"] == "click"
        assert computer_calls[0]["action"]["x"] == 100
        assert computer_calls[0]["action"]["y"] == 200

    @pytest.mark.asyncio
    async def test_call_authentication_error(self, sample_request):
        provider = OpenAIProvider("")
        with pytest.raises(AuthenticationError):
            await provider.call(sample_request, user_id="test-user")
