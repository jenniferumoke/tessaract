from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

from ..providers.provider import Provider
from .output_types import (
    AssistantMessage,
    OutputType,
    TextOutputItem,
)

if TYPE_CHECKING:
    from anthropic.types import Usage as AnthropicUsage
    from openai.types.responses.response_usage import ResponseUsage
    from openrouter.components.openresponsesresult import Usage as OpenRouterUsage
    from google.genai.types import GenerateContentResponseUsageMetadata as GoogleUsage


@dataclass
class ResponseError:
    message: str
    code: str | None = None

class ResponseStatus(str, Enum):
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    FAILED = "failed"
    CANCELLED = "cancelled"

class StopReason(str, Enum):
    END_TURN = "end_turn"
    MAX_TOKENS = "max_tokens"
    STOP_SEQUENCE = "stop_sequence"
    TOOL_USE = "tool_use"
    PAUSE_TURN = "pause_turn"
    COMPACTION =  "compaction"
    REFUSAL = "refusal"
    MODEL_CONTEXT_WINDOW_EXCEEDED = "model_context_window_exceeded"

class IncompleteReason(str, Enum):
    '''Why a response stopped before the model finished its turn (status is "incomplete").'''
    MAX_TOKENS = "max_tokens"
    CONTEXT_WINDOW = "context_window"
    CONTENT_FILTER = "content_filter"
    PAUSED = "paused"

@dataclass
class Usage:
    input_tokens: int
    output_tokens: int

    total_tokens: int | None = None

    cached_input_tokens: int | None = None
    cache_write_input_tokens: int | None = None
    reasoning_tokens: int | None = None

    # server tool calls by tool name, e.g. {"web_search": 2}; None when no server tools ran.
    # Anthropic reports these counts; for OpenAI they are the web_search_call items in the output.
    server_tool_requests: dict[str, int] | None = None


@dataclass
class Response:
    id: str
    model: str
    provider: Literal["anthropic", "openai", "openrouter", "google"] | None = None

    # keyword-only so the positional order of the other fields is unchanged
    status: ResponseStatus | None = field(default=None, kw_only=True)
    # set only when status is incomplete
    incomplete_reason: IncompleteReason | None = field(default=None, kw_only=True)

    output: list[OutputType] = field(
        default_factory=list,
    )

    usage: Usage | None = None
    error: ResponseError | None = None

    # the provider container the response's shell calls ran in. Pass it to ContainerEnvironment(container_id=...)
    # to keep using the container on the next request.
    container_id: str | None = field(default=None, kw_only=True)

    # finish_details: FinishDetails | None = None

    # provider_timestamps: ProviderTimestamps | None = None
    # telemetry: ResponseTelemetry | None = None

    # provider_metadata: dict[str, Any] = Field(
    #     default_factory=dict,
    # )

    raw_response: Any | None = field(
        default=None,
        repr=False,
    )

    @property
    def output_text(self) -> str:
        return "".join(
            block.text
            for item in self.output
            if isinstance(item, AssistantMessage)
            for block in item.content
            if isinstance(block, TextOutputItem)
        )

    @property
    def response_id(self) -> str:
        return self.id


@dataclass
class OpenAIResponse(Response):
    provider: Literal["openai"] = "openai"  # pyright: ignore[reportIncompatibleVariableOverride]
    provider_usage: ResponseUsage | None = field(default=None, repr=False)

    @property
    def input_tokens(self) -> int | None:
        return self.usage.input_tokens if self.usage is not None else None

    @property
    def cached_input_tokens(self) -> int | None:
        return self.usage.cached_input_tokens if self.usage is not None else None

@dataclass
class AnthropicResponse(Response):
    provider: Literal["anthropic"] = "anthropic"  # pyright: ignore[reportIncompatibleVariableOverride]
    # a StopReason, or the raw string for stop reasons Tessaract doesn't know yet
    stop_reason: StopReason | str | None = field(kw_only=True)

    provider_usage: AnthropicUsage | None = field(default=None, repr=False)
    
    @property
    def input_tokens(self) -> int | None:
        return self.usage.input_tokens if self.usage is not None else None

    @property
    def cached_input_tokens(self) -> int | None:
        return self.usage.cached_input_tokens if self.usage is not None else None


@dataclass
class OpenRouterResponse(Response):
    provider: Literal["openrouter"] = "openrouter"  # pyright: ignore[reportIncompatibleVariableOverride]
    provider_usage: OpenRouterUsage | None = field(default=None, repr=False)

    @property
    def input_tokens(self) -> int | None:
        return self.usage.input_tokens if self.usage is not None else None

    @property
    def cached_input_tokens(self) -> int | None:
        return self.usage.cached_input_tokens if self.usage is not None else None

    @property
    def cost(self) -> float | None:
        '''What OpenRouter charged for the request, in credits (US dollars). None when it isn't reported.'''
        cost = getattr(self.provider_usage, "cost", None)
        return cost if isinstance(cost, (int, float)) else None


@dataclass
class GoogleResponse(Response):
    provider: Literal["google"] = "google"  # pyright: ignore[reportIncompatibleVariableOverride]
    # the candidate's finish reason, e.g. "STOP" or "MAX_TOKENS"; None when the prompt was blocked
    finish_reason: str | None = field(default=None, kw_only=True)
    provider_usage: GoogleUsage | None = field(default=None, repr=False)

    @property
    def input_tokens(self) -> int | None:
        return self.usage.input_tokens if self.usage is not None else None

    @property
    def cached_input_tokens(self) -> int | None:
        return self.usage.cached_input_tokens if self.usage is not None else None
