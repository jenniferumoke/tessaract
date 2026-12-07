import sys
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal

from typing_extensions import Protocol

from ..errors import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    HistoryConversionError,
    status_error_class,
)

from ..types.output_types import (
    AssistantMessage,
    ComputerCallOutputItem,
    FunctionCallOutputItem,
    OutputItem,
    ProviderOutputItem,
    ShellCallOutputItem,
    TextOutputItem,
)
from ..providers.provider import Provider
from ..tools.computer import ComputerUseTool
from ..tools.function import FunctionTool, InputSchema
from ..tools.provider import ProviderTool
from ..tools.shell import ShellTool
from ..tools.web_search import UserLocation, WebSearchTool

if TYPE_CHECKING:
    from ..tools import Tool
    from ..types.input_types import ComputerToolResult, ProviderToolResult, ShellToolResult
    from ..types.request import Request
    from ..types.response import Response
    from ..types.streaming.event_types import StreamEventUnion


def _message_part_texts(message: Any) -> list[str]:
    '''The text of a native Responses API message's parts: output_text text and refusal messages.'''
    def field(obj: Any, name: str) -> Any:
        return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)

    # an item the OpenRouter SDK didn't recognize keeps its payload in .raw
    if getattr(message, "is_unknown", False):
        message = getattr(message, "raw", message)

    texts = []
    for part in field(message, "content") or []:
        text = field(part, "text") or field(part, "refusal")
        if isinstance(text, str):
            texts.append(text)
    return texts


class UserMessageProtocol(Protocol):
    role: Literal["user"] = "user"
    content: str | list[dict]
    cache: bool = False

class AssistantMessageProtocol(Protocol):
    type: Literal["assistant_message"] = "assistant_message"
    role: Literal["assistant"] = "assistant"
    content: TextOutputItem | list[TextOutputItem]
    raw: Any

class SystemPromptProtocol(Protocol):
    role: Literal["system"] = "system"
    content: str | list[dict]
    cache: bool = False

class FunctionToolResultProtocol(Protocol):
    type: Literal["function_tool_result"] = "function_tool_result"
    call_id: str
    result: Any
    is_error: bool = False
    cache: bool = False
    provider_options: dict[str, Any]

class FunctionToolSchemaProtocol(Protocol):
    name: str
    description: str
    input_schema: InputSchema | None
    strict: bool | None = None
    cache: bool = False
    provider_options: dict[str, Any]

class ReasoningParamsProtocol(Protocol):
    effort: Literal[
        "none", "minimal", "low", "medium", "high", "extra_high", "max"
    ] | None = None
    summary: Literal["omitted", "concise", "auto", "detailed", "updates"] | None = None
    budget: int | None = None
    mode: Literal["standard", "pro", "enabled", "between_tools", "adaptive", "disabled"] | None = None
    native_options: dict | None = None

class CacheParamsProtocol(Protocol):
    mode: Literal["implicit", "explicit"] | None = None
    retention: Literal["short", "long"] | None = None
    key: str | None = None

class ReasoningProtocol(Protocol):
    type: Literal["reasoning"] = "reasoning"
    text: str | None = None

class Adapter:
    # the provider a ProviderTool must be written for to be sent through this adapter
    provider_name: str

    def __init__(self, provider: Provider):
        self._provider = provider

    def map_input_message(self, item: UserMessageProtocol | SystemPromptProtocol) -> Any:
        raise NotImplementedError("not yet implemented...")

    def map_assistant_message(self, item: AssistantMessageProtocol) -> Any:
        raise NotImplementedError("not yet implemented...")

    def map_output_item(self, item: OutputItem) -> Any:
        '''Replays a previous output item (reasoning, function call, provider item) as native input.'''
        return item.raw

    def map_tool_result(self, item: FunctionToolResultProtocol) -> Any:
        raise NotImplementedError("not yet implemented...")

    # --- history from another provider ---------------------------------------

    def map_portable_text(self, text: str) -> Any:
        '''An assistant turn holding only text, for a message another provider wrote.'''
        raise NotImplementedError("not yet implemented...")

    def map_portable_function_call(self, item: FunctionCallOutputItem) -> Any:
        '''A function call another provider's model made, from its canonical fields alone.'''
        raise NotImplementedError("not yet implemented...")

    def map_foreign_item(self, item: AssistantMessage | OutputItem) -> Any | None:
        '''An item another provider produced, in a form this provider accepts, or None to leave it out.

            Native payloads (raw) only work on the provider that produced them, so text and function calls are
            rebuilt from their canonical fields. Reasoning, server tool calls and provider-only items have no
            portable form and are left out. Raises HistoryConversionError for a call your code answered with a
            result that this provider can't take, such as a computer use call.
        '''
        if isinstance(item, AssistantMessage | TextOutputItem):
            parts = [item] if isinstance(item, TextOutputItem) else item.content
            parts = parts if isinstance(parts, list) else [parts]
            text = "".join(part.text for part in parts)
            return self.map_portable_text(text) if text else None

        if isinstance(item, FunctionCallOutputItem):
            return self.map_portable_function_call(item)

        # an OpenAI or OpenRouter message kept native, e.g. one with a refusal: its text and refusals carry over
        if isinstance(item, ProviderOutputItem) and item.provider_type == "message":
            text = "".join(_message_part_texts(item.raw))
            return self.map_portable_text(text) if text else None

        if isinstance(item, ComputerCallOutputItem) or (
            isinstance(item, ShellCallOutputItem) and item.executed_by == "client"
        ):
            raise HistoryConversionError(
                f"This history has a {item.type} from {item.provider}, which can't be sent to "
                f"{self.provider_name}: there is no portable form for it or its result. Continue the "
                f"conversation on {item.provider}, or leave the call and its result out of the input."
            )

        return None

    def map_function_schema(self, tools: list[FunctionToolSchemaProtocol]) -> list:
        raise NotImplementedError("not yet implemented...")

    def map_tools(self, tools: Sequence["Tool"]) -> list:
        '''Maps canonical tool definitions to native ones, keeping their order.'''
        native = []

        for tool in tools:
            if isinstance(tool, FunctionTool):
                native.extend(self.map_function_schema([tool]))
            elif isinstance(tool, WebSearchTool):
                native.append(self.map_web_search_tool(tool))
            elif isinstance(tool, ComputerUseTool):
                native.append(self.map_computer_use_tool(tool))
            elif isinstance(tool, ShellTool):
                native.append(self.map_shell_tool(tool))
            elif isinstance(tool, ProviderTool):
                native.append(self.map_provider_tool(tool))
            elif isinstance(tool, type):
                # a tool class instead of an instance, e.g. tools=[WebSearchTool]
                raise TypeError(f"Pass {tool.__name__}(), an instance, not the class {tool.__name__}.")
            else:
                raise TypeError(
                    f"Unsupported tool type: {type(tool).__name__}. Use FunctionTool, WebSearchTool, "
                    "ComputerUseTool, ShellTool or ProviderTool."
                )

        return native

    def map_web_search_tool(self, tool: WebSearchTool) -> dict[str, Any]:
        raise NotImplementedError("not yet implemented...")

    def map_computer_use_tool(self, tool: ComputerUseTool) -> dict[str, Any]:
        raise NotImplementedError("not yet implemented...")

    def map_shell_tool(self, tool: ShellTool) -> dict[str, Any]:
        raise NotImplementedError("not yet implemented...")

    def _check_provider(self, kind: str, provider: str) -> None:
        if provider != self.provider_name:
            raise ValueError(
                f"This {kind} was written for {provider!r} and cannot be sent to {self.provider_name!r}. "
                f"Use a canonical type, or a {kind} for {self.provider_name!r}."
            )

    def map_provider_tool(self, tool: ProviderTool) -> dict[str, Any]:
        self._check_provider("ProviderTool", tool.provider)
        return dict(tool.definition)

    def map_computer_tool_result(self, item: "ComputerToolResult") -> Any:
        raise NotImplementedError("not yet implemented...")

    def map_shell_tool_result(self, item: "ShellToolResult") -> Any:
        raise NotImplementedError("not yet implemented...")

    def map_provider_tool_result(self, item: "ProviderToolResult") -> Any:
        self._check_provider("ProviderToolResult", item.provider)
        return dict(item.item)

    def _native_user_location(self, location: UserLocation) -> dict[str, Any]:
        # both providers take the same approximate location object
        return {"type": "approximate", **location.model_dump(exclude_none=True)}

    def map_reasoning_params(self, reasoning: ReasoningParamsProtocol | None) -> Any:
        raise NotImplementedError("not yet implemented...")
    
    def map_cache_params(self, cache: CacheParamsProtocol | None) -> dict[str, Any]:
        raise NotImplementedError("not yet implemented...")

    def map_reasoning(self, item: ReasoningProtocol) -> Any:
        raise NotImplementedError("not yet implemented")

    def map_error(self, exc: BaseException) -> APIError | None:
        '''The canonical error for an exception raised while calling the provider, or None to raise it unchanged.

            The base maps network errors the HTTP client raises itself (httpx); each adapter adds its SDK's errors.
        '''
        for module_name in ("httpx", "httpx2"):
            module = sys.modules.get(module_name)
            if module is None:
                continue
            if isinstance(exc, module.TimeoutException):
                return APITimeoutError(str(exc) or "Request timed out.", provider=self.provider_name, raw=exc)
            if isinstance(exc, module.TransportError):
                return APIConnectionError(str(exc) or "Connection error.", provider=self.provider_name, raw=exc)
        return None

    def _status_error(self, status_code: int, message: str, **fields: Any) -> APIStatusError:
        '''The APIStatusError subclass for an HTTP status, e.g. RateLimitError for 429.'''
        error_class = status_error_class(status_code)
        return error_class(message, provider=self.provider_name, status_code=status_code, **fields)

    def generate_sync(self, request: "Request") -> "Response":
        raise NotImplementedError("not yet implemented")

    def generate_stream(self, request: "Request") -> Iterator["StreamEventUnion"]:
        raise NotImplementedError("not yet implemented")
