import base64
import sys
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

from typing_extensions import Protocol

from ..errors import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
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
    from ..types.input_types import ComputerToolResult, FunctionToolResult, ProviderToolResult, ShellToolResult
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

# the function a client-executed shell call from another provider becomes, when it isn't sent as a native shell call
PORTABLE_SHELL_FUNCTION = "shell"

PortableShellForm: TypeAlias = Literal["shell", "function"]

# the function a computer use call from another provider becomes, when it isn't sent as a native computer call
PORTABLE_COMPUTER_FUNCTION = "computer"

PortableComputerForm: TypeAlias = Literal["computer", "function"]

# Anthropic scrolls by scroll-wheel clicks and OpenAI by pixels. A scroll converted between them counts one
# click as this many pixels, a typical scroll-wheel step; the screenshot that follows shows where it landed.
PIXELS_PER_SCROLL_CLICK = 100

# A screenshot sent to a provider that can't take images in a function result is replaced by this text
SCREENSHOT_PLACEHOLDER = "[A screenshot was taken here; this provider can't take images in a function result.]"


def responses_computer_function_result(item: "ComputerToolResult", text: str) -> "FunctionToolResult":
    '''The "computer" function's result for the Responses API (OpenAI and OpenRouter): text and an input_image.

        function_call_output has no error flag, and an error result is sent as JSON, which would hold the image
        as text, so an error is said in the text instead.
    '''
    from ..types.input_types import FunctionToolResult

    if item.screenshot is None:
        return FunctionToolResult(call_id=item.call_id, result=text, is_error=item.is_error, cache=item.cache)

    parts = [
        {"type": "input_text", "text": f"Error: {text}" if item.is_error else text},
        {"type": "input_image", "image_url": png_data_url(item.screenshot), "detail": "auto"},
    ]
    return FunctionToolResult(call_id=item.call_id, result=parts, cache=item.cache)


def png_data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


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

    def portable_shell_form(self, item: ShellCallOutputItem, tools: Sequence["Tool"]) -> PortableShellForm:
        '''How a client-executed shell call another provider's model made is sent to this provider.

            "shell" sends it as this provider's own client shell call, which needs a provider with one and a local
            ShellTool in the request, so the model sees the tool it called. "function" sends it as a call to a
            function named "shell" with {"commands": [...]} (or {"restart": true}), and its ShellToolResult as
            that function's result. The base always picks "function"; OpenAI and Anthropic pick "shell" when
            they can.
        '''
        return "function"

    def map_portable_shell_call(self, item: ShellCallOutputItem, form: PortableShellForm) -> Any:
        '''A client-executed shell call another provider's model made, from its canonical fields alone.

            The call id is kept, as for function calls, so the call's ShellToolResult still answers it.
        '''
        if form == "shell":
            raise NotImplementedError(f"{self.provider_name} has no client shell call to send this as.")

        arguments: dict[str, Any] = {"restart": True} if item.restart else {"commands": list(item.commands)}
        return self.map_portable_function_call(FunctionCallOutputItem(
            raw=None, call_id=item.call_id, name=PORTABLE_SHELL_FUNCTION, arguments=arguments, provider=item.provider,
        ))

    def map_portable_shell_result(self, item: "ShellToolResult", form: PortableShellForm) -> Any:
        '''The ShellToolResult for a shell call sent with map_portable_shell_call, in the same form.

            In the "function" form the result is a function result holding one {"stdout", "stderr", "exit_code"}
            object per command ("timed_out": true instead of an exit code when a command timed out), or
            "tool has been restarted." after a restart.
        '''
        if form == "shell":
            return self.map_shell_tool_result(item)

        from ..types.input_types import FunctionToolResult

        result: Any = [
            {"stdout": output.stdout, "stderr": output.stderr, "timed_out": True}
            if output.timed_out
            else {"stdout": output.stdout, "stderr": output.stderr, "exit_code": output.exit_code}
            for output in item.output
        ] or "tool has been restarted."

        # provider_options holds native shell result fields, which a function result doesn't take
        return self.map_tool_result(
            FunctionToolResult(call_id=item.call_id, result=result, is_error=item.is_error, cache=item.cache)
        )

    def portable_computer_form(
        self,
        item: ComputerCallOutputItem,
        tools: Sequence["Tool"],
        result: "ComputerToolResult | None" = None,
    ) -> PortableComputerForm:
        '''How a computer use call another provider's model made is sent to this provider.

            "computer" sends it as this provider's own computer call, rebuilt from the canonical actions, which
            needs a provider with computer use, a ComputerUseTool in the request (so the model sees the tool it
            called) and actions it can express. "function" sends it as a call to a function named "computer"
            with {"actions": [...]}, each action as its canonical JSON (see tessaract.types.computer_actions),
            and its ComputerToolResult as that function's result.

            result is the ComputerToolResult that answers the call, when the input has it: some results only
            fit one form, e.g. OpenAI needs a screenshot in every computer call result. The base always picks
            "function"; OpenAI and Anthropic pick "computer" when they can.

            Coordinates are never scaled: canonical coordinates are in the pixel space of the screenshots your
            code returns, which stays the same whichever provider the conversation moves to.
        '''
        return "function"

    def map_portable_computer_call(self, item: ComputerCallOutputItem, form: PortableComputerForm) -> Any:
        '''A computer use call another provider's model made, from its canonical fields alone.

            The call id is kept, as for function calls, so the call's ComputerToolResult still answers it.
            OpenAI's safety checks are left out: your code confirmed them, or not, before it ran the call.
        '''
        if form == "computer":
            raise NotImplementedError(f"{self.provider_name} has no computer call to send this as.")

        arguments = {"actions": [action.model_dump(mode="json") for action in item.actions]}
        return self.map_portable_function_call(FunctionCallOutputItem(
            raw=None, call_id=item.call_id, name=PORTABLE_COMPUTER_FUNCTION, arguments=arguments,
            provider=item.provider,
        ))

    def map_portable_computer_result(
        self, item: "ComputerToolResult", call: ComputerCallOutputItem, form: PortableComputerForm,
    ) -> Any:
        '''The ComputerToolResult for a computer call sent with map_portable_computer_call, in the same form.

            provider_options and acknowledged_safety_checks were written for the provider whose model made the
            call, so they're left out.
        '''
        item = item.model_copy(update={"provider_options": {}, "acknowledged_safety_checks": []})

        if form == "computer":
            return self.map_computer_tool_result(item)

        return self.map_tool_result(self.portable_computer_function_result(item))

    def _computer_result_text(self, item: "ComputerToolResult") -> str:
        return item.output or ("The computer actions failed." if item.is_error else "OK")

    def portable_computer_function_result(self, item: "ComputerToolResult") -> "FunctionToolResult":
        '''A ComputerToolResult as the result of the "computer" function.

            The result holds item.output, or "OK" ("The computer actions failed." with is_error) when it's
            empty, and the screenshot as an image. The base can't put an image in a function result, so it
            replaces the screenshot with SCREENSHOT_PLACEHOLDER; every built-in adapter sends the image.
        '''
        from ..types.input_types import FunctionToolResult

        text = self._computer_result_text(item)
        if item.screenshot is not None:
            text = f"{text}\n{SCREENSHOT_PLACEHOLDER}"
        return FunctionToolResult(call_id=item.call_id, result=text, is_error=item.is_error, cache=item.cache)

    def map_foreign_item(
        self,
        item: AssistantMessage | OutputItem,
        tools: Sequence["Tool"] = (),
        result: "ComputerToolResult | None" = None,
    ) -> Any | None:
        '''An item another provider produced, in a form this provider accepts, or None to leave it out.

            Native payloads (raw) only work on the provider that produced them, so text, function calls, and
            the shell and computer use calls your code ran (a local ShellTool, a ComputerUseTool) are rebuilt
            from their canonical fields. A shell call becomes this provider's own client shell call when it has
            one and tools offers a local ShellTool, and otherwise a call to a function named "shell"; see
            portable_shell_form. A computer use call becomes this provider's own computer call when it has one,
            tools offers a ComputerUseTool and the actions (and result, the ComputerToolResult that answers it)
            fit, and otherwise a call to a function named "computer"; see portable_computer_form. Their results
            are then sent in the same form, by Tessaract.send. Reasoning, server tool calls (including shell
            calls the provider ran in its container) and provider-only items have no portable form and are
            left out.

            Raises HistoryConversionError for a call your code answered whose result this provider can't
            take. Every call type Tessaract has today converts, so it's kept for future ones.
        '''
        if isinstance(item, AssistantMessage | TextOutputItem):
            parts = [item] if isinstance(item, TextOutputItem) else item.content
            parts = parts if isinstance(parts, list) else [parts]
            text = "".join(part.text for part in parts)
            return self.map_portable_text(text) if text else None

        if isinstance(item, FunctionCallOutputItem):
            return self.map_portable_function_call(item)

        if isinstance(item, ShellCallOutputItem) and item.executed_by == "client":
            return self.map_portable_shell_call(item, self.portable_shell_form(item, tools))

        # an OpenAI or OpenRouter message kept native, e.g. one with a refusal: its text and refusals carry over
        if isinstance(item, ProviderOutputItem) and item.provider_type == "message":
            text = "".join(_message_part_texts(item.raw))
            return self.map_portable_text(text) if text else None

        if isinstance(item, ComputerCallOutputItem):
            return self.map_portable_computer_call(item, self.portable_computer_form(item, tools, result))

        return None

    @staticmethod
    def _offers_local_shell(tools: Sequence["Tool"]) -> bool:
        return any(isinstance(tool, ShellTool) and tool.environment == "local" for tool in tools)

    @staticmethod
    def _offers_computer_use(tools: Sequence["Tool"]) -> bool:
        return any(isinstance(tool, ComputerUseTool) for tool in tools)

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
