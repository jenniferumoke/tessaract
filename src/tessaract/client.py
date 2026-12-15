import warnings
from collections import Counter
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, overload

from .adapters.adapter import Adapter, PortableComputerForm, PortableShellForm
from .errors import HistoryConversionWarning
from .adapters import AnthropicAdapter, GoogleAdapter, OpenAIAdapter, OpenRouterAdapter
from .providers import AnthropicProvider, GoogleProvider, OpenAIProvider, OpenRouterProvider
from .tools import Tool
from .types.input_types import ComputerToolResult, InputType, ShellToolResult, UserMessage
from .types.output_types import (
    AssistantMessage,
    ComputerCallOutputItem,
    FunctionCallOutputItem,
    OutputItem,
    ShellCallOutputItem,
    TextOutputItem,
)
from .types.request import CacheOptions, ReasoningOptions, Request
from .types.response import Response
from .types.streaming.event_types import (
    OutputItemCompletedEvent,
    ResponseCompletedEvent,
    ResponseFailedEvent,
    StreamEventUnion,
)

if TYPE_CHECKING:
    from .adapters.anthropic.anthropic_adapter import AnthropicAdapter
    from .adapters.google.google_adapter import GoogleAdapter
    from .adapters.openai.openai_adapter import OpenAIAdapter
    from .adapters.openrouter.openrouter_adapter import OpenRouterAdapter

InputItem: TypeAlias = str | InputType | AssistantMessage | OutputItem
Input: TypeAlias = str | Sequence[InputItem]

class Tessaract:
    def __init__(self, providers: dict[str, OpenAIProvider | AnthropicProvider | OpenRouterProvider | GoogleProvider]):
        self.providers = providers
        self.adapters: dict[str, OpenAIAdapter | AnthropicAdapter | OpenRouterAdapter | GoogleAdapter] = {}
        self.register_adapter()

    def register_adapter(self):
        for prefix, provider in self.providers.items():
            if isinstance(provider, OpenAIProvider):
                adapter = OpenAIAdapter(provider)
            elif isinstance(provider, AnthropicProvider):
                adapter = AnthropicAdapter(provider)
            elif isinstance(provider, OpenRouterProvider):
                adapter = OpenRouterAdapter(provider)
            elif isinstance(provider, GoogleProvider):
                adapter = GoogleAdapter(provider)
            else:
                raise NotImplementedError("not yet implemented")
            self.adapters[prefix] = adapter

    def _normalize_model_name(self, model: str):
        model_prefix, separator, model_name = model.partition("/")

        if not separator or not model_prefix or not model_name:
            raise ValueError(
                f"model must be of the form '<provider prefix>/<model name>', got {model!r}"
            )

        return (model_prefix, model_name)

    def _build_request_model(
        self,
        model: str,
        provider: str,
        input: Input,
        reasoning: ReasoningOptions | None,
        max_tokens: int | None,
        tools: Sequence[Tool],
        request_options: dict[str, Any],
        stream: bool,
        instructions: str | None = None,
        cache: CacheOptions | None = None
    ) -> Request:

        all_items = []
        adapter = self.adapters[provider]
        # history items another provider produced: what each became, for the warning
        converted: Counter[tuple[str, str]] = Counter()
        # client-executed shell calls another provider's model made, by call id: the form each was sent in,
        # so their ShellToolResults are sent in the same form
        portable_shell_calls: dict[str, PortableShellForm] = {}
        # the same for computer use calls, with the call, which a native result may need (e.g. split actions)
        portable_computer_calls: dict[str, tuple[ComputerCallOutputItem, PortableComputerForm]] = {}
        # the results in the input, by call id: a computer call's result can decide the form it's sent in
        computer_results = {} if isinstance(input, str) else {
            message.call_id: message for message in input if isinstance(message, ComputerToolResult)
        }

        if isinstance(input, str):
            converted_item = UserMessage(content=input)
            all_items.append(converted_item.raw(self.adapters[provider]))

        else:
            for message in input:
                if isinstance(message, str):
                    converted_item = UserMessage(content=message)
                    all_items.append(converted_item.raw(self.adapters[provider]))
                    
                elif isinstance(message, ShellToolResult) and message.call_id in portable_shell_calls:
                    all_items.append(adapter.map_portable_shell_result(message, portable_shell_calls[message.call_id]))

                elif isinstance(message, ComputerToolResult) and message.call_id in portable_computer_calls:
                    call, form = portable_computer_calls[message.call_id]
                    all_items.append(adapter.map_portable_computer_result(message, call, form))

                elif isinstance(message, InputType):
                    all_items.append(message.raw(self.adapters[provider]))

                elif isinstance(message, AssistantMessage | OutputItem) and self._is_foreign(adapter, message):
                    if isinstance(message, ShellCallOutputItem) and message.executed_by == "client":
                        portable_shell_calls[message.call_id] = adapter.portable_shell_form(message, tools)
                    result = None
                    if isinstance(message, ComputerCallOutputItem):
                        result = computer_results.get(message.call_id)
                        form = adapter.portable_computer_form(message, tools, result)
                        portable_computer_calls[message.call_id] = (message, form)
                    native = adapter.map_foreign_item(message, tools, result)
                    converted[(getattr(message, "provider", ""), self._conversion_label(message, native))] += 1
                    if native is not None:
                        all_items.append(native)

                elif isinstance(message, AssistantMessage):  # noqa: SIM114
                    all_items.append(self.adapters[provider].map_assistant_message(message))

                elif isinstance(message, OutputItem):
                    native = self.adapters[provider].map_output_item(message)
                    # an item built from several native items, e.g. an OpenAI hosted shell call and its output
                    if isinstance(native, list):
                        all_items.extend(native)
                    else:
                        all_items.append(native)

                else:
                    raise TypeError(f"Unsupported input type: {type(message).__name__}")

        if converted:
            self._warn_converted(adapter, converted)

        return Request(
            model=model,
            input=all_items,
            reasoning=reasoning,
            tools=list(tools),
            provider_options=request_options,
            stream=stream,
            max_tokens=max_tokens,
            instructions=instructions,
            cache=cache
        )

    @staticmethod
    def _is_foreign(adapter: Adapter, item: AssistantMessage | OutputItem) -> bool:
        provider = getattr(item, "provider", None)
        return provider is not None and provider != adapter.provider_name

    @staticmethod
    def _conversion_label(item: AssistantMessage | OutputItem, native: Any) -> str:
        if native is None:
            return f"dropped {getattr(item, 'type', type(item).__name__)}"
        if isinstance(item, FunctionCallOutputItem):
            return "function_call"
        if isinstance(item, ShellCallOutputItem):
            return "shell_call"
        if isinstance(item, ComputerCallOutputItem):
            return "computer_call"
        return "message"

    @staticmethod
    def _warn_converted(adapter: Adapter, converted: Counter[tuple[str, str]]) -> None:
        sources = sorted({source for source, _ in converted})
        kept = [f"{count} {label}" for (_, label), count in sorted(converted.items()) if not label.startswith("dropped")]
        dropped = [
            f"{count} {label.removeprefix('dropped ')}"
            for (_, label), count in sorted(converted.items())
            if label.startswith("dropped")
        ]
        message = (
            f"The input has items from {' and '.join(sources)}; they were converted for {adapter.provider_name}."
        )
        if kept:
            message += f" Sent in a portable form: {', '.join(kept)}."
        if dropped:
            message += f" Left out, since only the provider that produced them can read them: {', '.join(dropped)}."
        message += " See tessaract.HistoryConversionWarning."
        # stacklevel points at the caller of send
        warnings.warn(message, HistoryConversionWarning, stacklevel=4)

    @staticmethod
    def _stamp(items: Sequence[Any], provider_name: str) -> None:
        '''Records which provider produced each output item, so a history can be sent to another provider.'''
        for item in items:
            if isinstance(item, AssistantMessage | OutputItem) and getattr(item, "provider", "") is None:
                setattr(item, "provider", provider_name)
            if isinstance(item, AssistantMessage):
                content = item.content if isinstance(item.content, list) else [item.content]
                for part in content:
                    if isinstance(part, TextOutputItem) and part.provider is None:
                        part.provider = provider_name  # type: ignore[assignment]

    @overload
    def send(
            self, model: str, 
            input: Input,
            stream: Literal[False] = False,
            reasoning: ReasoningOptions | None = None,
            tools: Sequence[Tool] | None = None,
            request_options: dict[str, Any] | None = None,
            max_tokens: int | None = None,
            instructions: str | None = None,
            cache: CacheOptions | None = None
            ) -> Response: ...


    @overload
    def send(
            self, model: str, 
            input: Input,
            stream: Literal[True],
            reasoning: ReasoningOptions | None = None,
            tools: Sequence[Tool] | None = None,
            request_options: dict[str, Any] | None = None,
            max_tokens: int | None = None,
            instructions: str | None = None,
            cache: CacheOptions | None = None
            ) -> Iterator[StreamEventUnion]: ...

    @overload
    def send(
        self,
        model: str,
        input: Input,
        stream: bool,
        reasoning: ReasoningOptions | None = None,
        tools: Sequence[Tool] | None = None,
        request_options: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        instructions: str | None = None,
        cache: CacheOptions | None = None
    ) -> Response | Iterator[StreamEventUnion]: ...


    def send(
            self, model: str, 
            input: Input,
            stream: bool = False,
            reasoning: ReasoningOptions | None = None,
            tools: Sequence[Tool] | None = None,
            request_options: dict[str, Any] | None = None,
            max_tokens: int | None = None,
            instructions: str | None = None,
            cache: CacheOptions | None = None
        ) -> Response | Iterator[StreamEventUnion]:
        '''Send a request to the provider registered under the model's prefix.

            Args:
                model: "<provider prefix>/<model name>", e.g. "oai/gpt-5.6-luna" or "ant/claude-opus-5-5".
                    Only the first "/" separates the prefix, so OpenRouter models keep theirs, e.g.
                    "or/anthropic/claude-sonnet-5.5".
                input: a string, or a list of strings, input items and output items from earlier responses.
                stream: return an iterator of stream events instead of a Response.
                reasoning: canonical reasoning options, mapped to each provider's native parameters.
                tools: tools the model may use: FunctionTools you run, server tools the provider runs
                    (WebSearchTool), and native definitions (ProviderTool).
                request_options: native request parameters, merged in. Canonical parameters win.
                max_tokens: the maximum number of output tokens. Sent to OpenAI as max_output_tokens
                    (omitted when None). Anthropic requires it: when None, the Anthropic adapter sends
                    DEFAULT_ANTHROPIC_MAX_TOKENS (16,000). Setting it explicitly is recommended for
                    Anthropic models, since output limits differ between models.
                instructions: system instructions for this request. Sent to OpenAI as the native
                    instructions parameter, and to Anthropic as the first block of system.
                cache: canonical prompt caching options. Sent to Anthropic as top-level cache_control
                    (automatic caching), to OpenAI as prompt_cache_key, and to OpenRouter as both.

            History from another provider:
                Every output item records the provider that produced it (item.provider). When the input holds
                items from a different provider, messages, function calls, and the shell and computer use
                calls your code ran (a local ShellTool, a ComputerUseTool) are sent in a portable form, and
                reasoning, server tool calls (including shell calls the provider ran in its container) and other
                provider-only items are left out. A HistoryConversionWarning says what was converted.

                A shell call becomes the target's own client shell call when it has one (OpenAI's shell_call,
                Anthropic's bash tool_use) and tools has a local ShellTool. Otherwise, and always on Google and
                OpenRouter, it becomes a call to a function named "shell" with {"commands": [...]}. Its
                ShellToolResult, later in the input, is sent in the same form with the same call id.

                A computer use call becomes the target's own computer call (OpenAI's computer_call, Anthropic's
                computer toolset tool_use blocks) when tools has a ComputerUseTool and the target can express
                every action, and OpenAI also needs the call's ComputerToolResult to be a screenshot alone.
                Otherwise, and always on Google and OpenRouter, it becomes a call to a function named "computer"
                with {"actions": [...]}, the canonical actions as JSON, and its result holds the result's output
                text and screenshot. Its ComputerToolResult is sent in the same form with the same call id.

            Raises:
                tessaract.HistoryConversionError: the input has a call from another provider, answered by your
                    code, with no portable form. Every call type Tessaract has today converts.
                tessaract.APIError: the provider request failed, on any provider. Subclasses name the cause,
                    e.g. AuthenticationError, RateLimitError or APIConnectionError; the provider SDK's
                    exception is in .raw. A stream raises it while you iterate; an error the provider
                    reports inside a stream that has started arrives as a response.failed event instead.
        '''

        provider, model = self._normalize_model_name(model=model)

        if provider not in self.providers:
            raise ValueError("provider prefix must match registered provider in tessaract object")

        _tools = tools if tools is not None else []

        _request_options = request_options if request_options is not None else {}

        _tessaract_request = self._build_request_model(
            model=model,
            input=input,
            provider=provider,
            reasoning=reasoning,
            tools=_tools,
            request_options=_request_options,
            stream=stream,
            max_tokens=max_tokens,
            instructions=instructions,
            cache=cache
        )

        adapter = self.adapters[provider]

        if stream:
            return self._canonical_errors(adapter, adapter.generate_stream(request=_tessaract_request))

        try:
            response = adapter.generate_sync(request=_tessaract_request)
        except Exception as exc:
            error = adapter.map_error(exc)
            if error is None:
                raise
            raise error from exc

        self._stamp(getattr(response, "output", None) or [], adapter.provider_name)
        return response

    @staticmethod
    def _canonical_errors(adapter: Adapter, events: Iterator[StreamEventUnion]) -> Iterator[StreamEventUnion]:
        '''Passes a stream's events through, raising a provider SDK's exception as a tessaract APIError.

            Output items are stamped with the provider as they arrive.
        '''
        try:
            for event in events:
                if isinstance(event, OutputItemCompletedEvent):
                    Tessaract._stamp([event.item], adapter.provider_name)
                elif isinstance(event, ResponseCompletedEvent | ResponseFailedEvent) and event.response is not None:
                    Tessaract._stamp(event.response.output, adapter.provider_name)
                yield event
        except Exception as exc:
            error = adapter.map_error(exc)
            if error is None:
                raise
            raise error from exc
