import json
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ...errors import APIError, AuthenticationError, UnsupportedToolOptionError, retry_after_seconds
from ...providers.google_provider import GoogleProvider
from ...tools.computer import ComputerUseTool
from ...tools.function import InputSchema, Property
from ...tools.shell import ShellTool
from ...tools.web_search import WebSearchTool
from ...types.input_types import ComputerToolResult, FunctionToolResult, ProviderToolResult, ShellToolResult
from ...types.output_types import (
    ComputerCallOutputItem,
    Annotation,
    AssistantMessage,
    FunctionCallOutputItem,
    OutputItem,
    OutputType,
    ProviderOutputItem,
    ReasoningOutputItem,
    ShellCallOutputItem,
    TextOutputItem,
    WebSearchCallOutputItem,
    WebSource,
)
from ...types.request import Request
from ...types.response import (
    GoogleResponse,
    IncompleteReason,
    ResponseError,
    ResponseStatus,
    Usage,
)
from ...types.streaming.event_types import (
    FunctionCallArgumentDeltaEvent,
    OutputItemCompletedEvent,
    ReasoningStartedEvent,
    ReasoningSummaryDeltaEvent,
    ResponseCompletedEvent,
    ResponseFailedEvent,
    ResponseStartedEvent,
    ServerToolCallStartedEvent,
    StreamEventUnion,
    TextDeltaEvent,
    ToolCallStartedEvent,
)
from ..adapter import (
    Adapter,
    AssistantMessageProtocol,
    CacheParamsProtocol,
    FunctionToolResultProtocol,
    FunctionToolSchemaProtocol,
    ReasoningParamsProtocol,
    SystemPromptProtocol,
    UserMessageProtocol,
    PortableComputerForm,
    PortableShellForm,
)

if TYPE_CHECKING:
    from ...tools import Tool
    from google.genai import types as genai_types

# server tool calls (tool_call parts) by native tool type, with the name used in events and usage
_SERVER_TOOL_NAMES = {
    "GOOGLE_SEARCH_WEB": "web_search",
    "GOOGLE_SEARCH_IMAGE": "image_search",
    "URL_CONTEXT": "url_context",
    "GOOGLE_MAPS": "google_maps",
    "FILE_SEARCH": "file_search",
}
_WEB_SEARCH_TOOL_TYPE = "GOOGLE_SEARCH_WEB"

_THINKING_LEVELS = {
    "minimal": "MINIMAL",
    "low": "LOW",
    "medium": "MEDIUM",
    "high": "HIGH",
    "extra_high": "XHIGH",
}

# finish reasons that end the turn normally
_COMPLETED_FINISH_REASONS = {"STOP"}
# the response was cut off or withheld by a content filter
_FILTERED_FINISH_REASONS = {
    "SAFETY", "RECITATION", "LANGUAGE", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION", "IMAGE_OTHER", "MODEL_ARMOR",
}
# the model produced something the API couldn't use
_FAILED_FINISH_REASONS = {
    "MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL", "TOO_MANY_TOOL_CALLS", "MISSING_THOUGHT_SIGNATURE",
    "MALFORMED_RESPONSE", "NO_IMAGE",
}

# config fields Tessaract sets from typed parameters; they win over request_options
_CANONICAL_CONFIG_FIELDS = {"system_instruction", "max_output_tokens", "tools", "thinking_config"}


def _enum_value(value) -> str | None:
    '''The string value of a Gen AI SDK enum, or the string itself.'''
    if value is None:
        return None
    return getattr(value, "value", value)


def _field(obj, name: str):
    '''Reads a field from a native part, which can be an SDK model or a dict written by the caller.'''
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


@dataclass
class _StreamState:
    '''What one stream has seen so far. Gemini streams parts, split into chunks, with no start or stop events.'''
    # the parts so far, with neighbouring text chunks joined back into one part
    parts: list = field(default_factory=list)
    # the canonical items already reported done; the parts after them are still open
    done_items: int = 0
    done_parts: int = 0
    started: bool = False
    response_id: str | None = None
    model: str | None = None
    last_chunk: Any = None
    usage_chunk: Any = None
    # the candidate's fields other than its content, from every chunk that set them: the finish reason
    # and grounding can arrive before the last chunk
    candidate: Any = None
    prompt_feedback: Any = None


# sent as the thought signature of a function call that didn't come from Gemini
FOREIGN_THOUGHT_SIGNATURE = b"skip_thought_signature_validator"


class GoogleAdapter(Adapter):
    '''Maps Tessaract requests to the Gemini generateContent API through the Google Gen AI SDK.

        Gemini returns a thought signature on some parts. It has to be sent back with the part, so model
        output keeps its native parts in raw and replaying the output sends them unchanged.
    '''
    provider_name = "google"

    def __init__(self, provider: GoogleProvider):
        super().__init__(provider)
        self._client = provider.client

    @property
    def _vertexai(self) -> bool:
        return bool(getattr(self._client, "vertexai", False))

    # --- input ------------------------------------------------------------

    def _as_parts(self, content) -> list:
        if isinstance(content, str):
            return [{"text": content}]

        parts = []
        for part in content:
            # a canonical text block, as written for the other providers, is turned into a Gemini text part
            if isinstance(part, dict) and part.get("type") == "text" and "text" in part:
                parts.append({"text": part["text"]})
            else:
                parts.append(part)
        return parts

    def map_input_message(self, item: UserMessageProtocol | SystemPromptProtocol):
        # system prompts are moved to system_instruction in _build_request_kwargs.
        # cache=True has no Gemini equivalent: Gemini caches prompt prefixes automatically.
        return {"role": item.role, "parts": self._as_parts(item.content)}

    def _native_part(self, obj):
        '''obj as a Gemini Part, or None. A dict is a Part from a saved history (load_history) when it validates.'''
        from google.genai import types
        from pydantic import ValidationError

        if isinstance(obj, types.Part):
            return obj
        if isinstance(obj, dict):
            try:
                return types.Part.model_validate(obj)
            except ValidationError:
                return None
        return None

    def map_assistant_message(self, item: AssistantMessageProtocol):
        # a message from a Gemini response is replayed with its native parts, thought signatures included
        raw = item.raw if isinstance(item.raw, list) else [item.raw]
        parts = [self._native_part(part) for part in raw]
        if parts and all(part is not None for part in parts):
            return {"role": "model", "parts": parts}

        parts = item.content if isinstance(item.content, list) else [item.content]
        return {"role": "model", "parts": [{"text": part.text} for part in parts]}

    def map_portable_text(self, text: str) -> dict[str, Any]:
        return {"role": "model", "parts": [{"text": text}]}

    def map_portable_function_call(self, item: FunctionCallOutputItem) -> dict[str, Any]:
        # Gemini 3 and later reject a function call in the history without a thought signature. A call another
        # model made has none, and this is the value Google documents for history it didn't produce.
        return {"role": "model", "parts": [{
            "function_call": {"id": item.call_id, "name": item.name, "args": item.arguments},
            "thought_signature": FOREIGN_THOUGHT_SIGNATURE,
        }]}

    def portable_shell_form(self, item: ShellCallOutputItem, tools: Sequence["Tool"]) -> PortableShellForm:
        '''A client-executed shell call from another provider, always as a call to a function named "shell".

            Gemini has no shell tool, so the call is sent as a function call, with the foreign thought signature
            map_portable_function_call adds, and its ShellToolResult as that function's result.
        '''
        return "function"

    def portable_computer_form(
        self, item: ComputerCallOutputItem, tools: Sequence["Tool"], result: ComputerToolResult | None = None,
    ) -> PortableComputerForm:
        '''A computer use call from another provider, always as a call to a function named "computer".

            Gemini's computer use has its own predefined functions and normalized coordinates, which have no
            canonical mapping, so the call is sent as a function call with the foreign thought signature
            map_portable_function_call adds, and its ComputerToolResult as that function's result.
        '''
        return "function"

    def portable_computer_function_result(self, item: ComputerToolResult) -> FunctionToolResult:
        '''As the base, with the screenshot as inline image data in the function_response's parts.'''
        if item.screenshot is None:
            return super().portable_computer_function_result(item)

        return FunctionToolResult(
            call_id=item.call_id,
            result=self._computer_result_text(item),
            is_error=item.is_error,
            cache=item.cache,
            provider_options={"parts": [{"inline_data": {"mime_type": "image/png", "data": item.screenshot}}]},
        )

    def map_output_item(self, item: OutputItem):
        # reasoning, function calls and server tool parts are replayed unchanged, thought signatures included,
        # and merged into one model turn in _assemble_contents
        parts = item.raw if isinstance(item.raw, list) else [item.raw]
        return {"role": "model", "parts": list(parts)}

    def _function_response(self, result, is_error: bool) -> dict[str, Any]:
        '''Gemini takes a function's result as a JSON object: "output" holds the result, "error" an error.'''
        key = "error" if is_error else "output"

        if isinstance(result, dict) and not is_error:
            return json.loads(json.dumps(result, default=str))

        if isinstance(result, str):
            return {key: result}

        return {key: json.loads(json.dumps(result, default=str))}

    def map_tool_result(self, item: FunctionToolResultProtocol):
        # Gemini needs the function's name; _assemble_contents fills it in from the call in the history.
        # provider_options adds native function_response fields, e.g. {"name": ...} or {"parts": [...]}.
        function_response = {
            **item.provider_options,
            "id": item.call_id,
            "response": self._function_response(item.result, item.is_error),
        }
        return {"role": "user", "parts": [{"function_response": function_response}]}

    def map_computer_tool_result(self, item: ComputerToolResult):
        raise UnsupportedToolOptionError(
            "Gemini computer use has no canonical mapping yet. Use a ProviderTool and ProviderToolResult."
        )

    def map_shell_tool_result(self, item: ShellToolResult):
        raise UnsupportedToolOptionError(
            "Gemini has no shell tool. Use a FunctionTool that runs the command, or a ProviderTool for code execution."
        )

    def map_provider_tool_result(self, item: ProviderToolResult):
        native = super().map_provider_tool_result(item)
        # a part, such as a function_response, goes in a user turn; a full content is sent as is
        return native if "role" in native else {"role": "user", "parts": [native]}

    def _assemble_contents(self, items: list) -> tuple[list, list]:
        '''Splits the mapped input into system parts and alternating user/model turns.

            Gemini keeps system prompts out of contents, and expects one model turn per response followed by
            one user turn with every function response. Neighbouring items with the same role are merged.
            Function responses get the name of their call, which Gemini requires.
        '''
        system: list = []
        contents: list = []
        call_names: dict[str, str] = {}

        for item in items:
            if not isinstance(item, dict) or "role" not in item:
                raise TypeError(f"Unsupported Gemini input item: {item!r}")

            role = item["role"]
            parts = list(item.get("parts") or [])

            if role == "model":
                for part in parts:
                    call = _field(part, "function_call")
                    call_id, name = _field(call, "id"), _field(call, "name")
                    if call_id and name:
                        call_names[call_id] = name

            elif role == "user":
                parts = [self._with_call_name(part, call_names) for part in parts]

            if role == "system":
                system.extend(parts)
            elif contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({**item, "parts": parts})

        return system, contents

    def _with_call_name(self, part, call_names: dict[str, str]):
        response = part.get("function_response") if isinstance(part, dict) else None
        if not isinstance(response, dict) or response.get("name"):
            return part

        call_id = response.get("id")
        if call_id not in call_names:
            raise ValueError(
                f"No function call with call_id {call_id!r} comes before its result in the input. Gemini needs "
                "the function's name: add the call's output item to the input, or pass "
                "provider_options={'name': ...} to the FunctionToolResult."
            )

        return {**part, "function_response": {**response, "name": call_names[call_id]}}

    # --- tools ------------------------------------------------------------

    def _native_property(self, prop: Property) -> dict[str, Any]:
        native: dict[str, Any] = {"type": prop.type}

        if prop.description is not None:
            native["description"] = prop.description

        if prop.enum is not None:
            native["enum"] = prop.enum

        if prop.items is not None:
            native["items"] = self._native_property(prop.items)

        if prop.properties is not None:
            native["properties"] = {name: self._native_property(nested) for name, nested in prop.properties.items()}

        if prop.required is not None:
            native["required"] = prop.required

        if prop.additionalProperties is not None:
            native["additionalProperties"] = prop.additionalProperties

        return native

    def _native_tool_parameters(self, input_schema: InputSchema) -> dict[str, Any]:
        native: dict[str, Any] = {
            "type": input_schema.type,
            "properties": {name: self._native_property(prop) for name, prop in input_schema.properties.items()},
        }

        if input_schema.required:
            native["required"] = input_schema.required

        if input_schema.additionalProperties is not None:
            native["additionalProperties"] = input_schema.additionalProperties

        return native

    def map_function_schema(self, tools: Sequence[FunctionToolSchemaProtocol]) -> list:
        '''Maps function tools to one Gemini tool holding their function declarations.

            Parameters are sent as JSON Schema (parameters_json_schema). Gemini has no strict mode, so strict
            is not sent; cache is ignored, since Gemini caches prompt prefixes automatically.
        '''
        declarations = []

        for tool in tools:
            declaration: dict[str, Any] = {"name": tool.name, "description": tool.description}

            if tool.input_schema is not None:
                declaration["parameters_json_schema"] = self._native_tool_parameters(tool.input_schema)

            canonical_keys = {"name", "description", "parameters_json_schema"}
            extra_fields = {key: value for key, value in tool.provider_options.items() if key not in canonical_keys}
            declarations.append({**extra_fields, **declaration})

        return [{"function_declarations": declarations}]

    def map_tools(self, tools: Sequence["Any"]) -> list:
        '''Maps tools to Gemini tools. Function declarations are collected into one tool, where the first one was.'''
        native = super().map_tools(tools)

        merged: list = []
        functions: dict[str, Any] | None = None

        for tool in native:
            if set(tool) == {"function_declarations"}:
                if functions is None:
                    functions = {"function_declarations": []}
                    merged.append(functions)
                functions["function_declarations"].extend(tool["function_declarations"])
            else:
                merged.append(tool)

        return merged

    def map_web_search_tool(self, tool: WebSearchTool) -> dict[str, Any]:
        '''Maps WebSearchTool to Grounding with Google Search.

            blocked_domains is sent as exclude_domains, which only Gemini Enterprise (Vertex AI) accepts.
            provider_options adds native google_search fields, e.g. {"time_range_filter": {...}}.
        '''
        unsupported = [name for name in ("max_uses", "allowed_domains", "user_location") if getattr(tool, name) is not None]
        if tool.blocked_domains is not None and not self._vertexai:
            unsupported.append("blocked_domains")

        if unsupported:
            raise UnsupportedToolOptionError(
                f"Gemini Google Search does not support {', '.join(unsupported)}"
                + (" on the Gemini Developer API; blocked_domains needs Gemini Enterprise" if "blocked_domains" in unsupported else "")
                + ". Remove "
                + ("them" if len(unsupported) > 1 else "it")
                + " from the WebSearchTool."
            )

        native = dict(tool.provider_options)
        if tool.blocked_domains is not None:
            native["exclude_domains"] = tool.blocked_domains

        return {"google_search": native}

    def map_computer_use_tool(self, tool: ComputerUseTool) -> dict[str, Any]:
        raise UnsupportedToolOptionError(
            "Gemini computer use uses its own predefined functions and normalized coordinates, which have no "
            "canonical mapping yet. Use ProviderTool(provider='google', definition={'computer_use': {...}})."
        )

    def map_shell_tool(self, tool: ShellTool) -> dict[str, Any]:
        raise UnsupportedToolOptionError(
            "Gemini has no shell tool: its code execution runs Python, not shell commands. Use a FunctionTool, or "
            "ProviderTool(provider='google', definition={'code_execution': {}}) for code execution."
        )

    # --- request parameters ------------------------------------------------

    def map_reasoning_params(self, reasoning: ReasoningParamsProtocol | None) -> dict[str, Any]:
        '''Maps ReasoningOptions to Gemini's thinking_config.

            effort is sent as thinking_level ("extra_high" as XHIGH), and budget as thinking_budget; Gemini takes
            one or the other. effort "none" or mode "disabled" send a thinking_budget of 0, which turns thinking
            off on models that allow it. summary turns on include_thoughts, which returns thought summaries;
            "omitted" leaves them out. native_options adds native thinking_config fields; the typed fields win.
        '''
        if reasoning is None:
            return {}

        config: dict[str, Any] = {}
        mode = reasoning.mode
        disabled = reasoning.effort == "none" or mode == "disabled"

        if mode not in (None, "enabled", "adaptive", "disabled"):
            raise ValueError(f'Gemini does not support mode: {mode!r}. Use "enabled", "adaptive" or "disabled".')

        if disabled:
            if reasoning.budget not in (None, 0) or reasoning.effort not in (None, "none") or mode not in (None, "disabled"):
                raise ValueError('effort="none" and mode="disabled" turn thinking off and cannot be used with a budget, effort or mode.')
            config["thinking_budget"] = 0

        elif reasoning.effort is not None and reasoning.budget is not None:
            raise ValueError("Gemini takes a thinking effort (thinking_level) or a budget (thinking_budget), not both.")

        elif reasoning.effort is not None:
            if reasoning.effort not in _THINKING_LEVELS:
                raise ValueError(
                    f"Gemini does not support effort: {reasoning.effort!r}. "
                    'Use "none", "minimal", "low", "medium", "high" or "extra_high".'
                )
            config["thinking_level"] = _THINKING_LEVELS[reasoning.effort]

        elif reasoning.budget is not None:
            if reasoning.budget < 0:
                raise ValueError(f"Gemini thinking budget must be 0 or more, got {reasoning.budget}.")
            config["thinking_budget"] = reasoning.budget

        match reasoning.summary:
            case None:
                pass
            case "auto" | "concise" | "detailed":
                config["include_thoughts"] = True
            case "omitted":
                config["include_thoughts"] = False
            case _:
                raise ValueError(
                    f"Gemini does not accept reasoning summary {reasoning.summary!r}. "
                    'Use "auto", "concise", "detailed" or "omitted".'
                )

        return {"thinking_config": {**(reasoning.native_options or {}), **config}}

    def map_cache_params(self, cache: CacheParamsProtocol | None) -> dict[str, Any]:
        '''Gemini caches prompt prefixes automatically and has no per-request cache options, so CacheOptions is
            ignored. Explicit caches are separate resources: pass request_options={"cached_content": name}.
        '''
        return {}

    def map_reasoning(self, item):
        raise NotImplementedError("Gemini reasoning is replayed from its native parts.")

    def _build_request_kwargs(self, request: Request) -> dict[str, Any]:
        '''The arguments for models.generate_content: model, contents and config.

            request_options are native GenerateContentConfig fields, e.g. temperature or safety_settings;
            the typed parameters win. A tool_config in request_options is merged with the one Tessaract sets.
        '''
        provider_options = dict(request.provider_options or {})

        for key in ("model", "contents"):
            if key in provider_options:
                raise ValueError(f"{key} is set by send(); remove it from request_options.")

        if "instructions" in provider_options:
            raise ValueError(
                "Gemini has no instructions request option. "
                "Pass instructions=... to send(), or add a SystemPrompt to the input."
            )

        native_config = provider_options.pop("config", None) or {}
        if not isinstance(native_config, dict):
            native_config = native_config.model_dump(exclude_none=True)
        config: dict[str, Any] = {**native_config, **provider_options}

        system, contents = self._assemble_contents(request.input)

        if request.instructions is not None:
            system = [{"text": request.instructions}, *system]

        canonical: dict[str, Any] = {}

        if system:
            canonical["system_instruction"] = {"parts": system}

        if request.max_tokens is not None:
            canonical["max_output_tokens"] = request.max_tokens

        if request.tools:
            tools = self.map_tools(request.tools)
            canonical["tools"] = tools
            # Tessaract returns function calls for your code to run, so the SDK never runs them itself
            config.setdefault("automatic_function_calling", {"disable": True})

            # server tool calls come back as tool_call and tool_response parts. The Gemini Developer API needs
            # this to combine Google Search with function calling; Gemini Enterprise doesn't support it.
            if not self._vertexai and any(set(tool) - {"function_declarations"} for tool in tools):
                tool_config = config.get("tool_config") or {}
                if not isinstance(tool_config, dict):
                    tool_config = tool_config.model_dump(exclude_none=True)
                config["tool_config"] = {"include_server_side_tool_invocations": True, **tool_config}

        canonical.update(self.map_reasoning_params(request.reasoning))
        canonical.update(self.map_cache_params(request.cache))

        native_thinking = config.get("thinking_config")
        if "thinking_config" in canonical and native_thinking is not None:
            if not isinstance(native_thinking, dict):
                native_thinking = native_thinking.model_dump(exclude_none=True)
            # keep other native thinking_config fields; the typed ones win
            canonical["thinking_config"] = {**native_thinking, **canonical["thinking_config"]}

        config = {**{key: value for key, value in config.items() if key not in canonical}, **canonical}

        kwargs: dict[str, Any] = {"model": request.model, "contents": contents}
        if config:
            kwargs["config"] = config

        return kwargs

    # --- output -----------------------------------------------------------

    def _part_kind(self, part) -> str:
        if _field(part, "function_call") is not None:
            return "function_call"
        if _field(part, "tool_call") is not None:
            return "tool_call"
        if _field(part, "tool_response") is not None:
            return "tool_response"
        # an empty text part only carries a signature, or ends a stream
        if _field(part, "text"):
            return "thought" if _field(part, "thought") else "text"

        for name in ("executable_code", "code_execution_result", "inline_data", "file_data", "function_response"):
            if _field(part, name) is not None:
                return name

        if _field(part, "thought_signature") is not None:
            return "thought_signature"

        return "empty"

    def _with_call_id(self, part):
        '''Gives a function call without an id (older models) one, so its result can be matched to it.'''
        call = part.function_call
        if call.id:
            return part
        return part.model_copy(update={"function_call": call.model_copy(update={"id": f"call_{uuid.uuid4().hex}"})})

    def _search_call_item(self, call_part, response_part) -> WebSearchCallOutputItem:
        call = _field(call_part, "tool_call") if call_part is not None else None
        response = _field(response_part, "tool_response") if response_part is not None else None
        call_id = _field(call, "id") if call is not None else _field(response, "id")

        args = (_field(call, "args") or {}) if call is not None else {}
        queries = args.get("queries") or ([args["query"]] if isinstance(args.get("query"), str) else [])

        return WebSearchCallOutputItem(
            raw=[part for part in (call_part, response_part) if part is not None],
            provider="google",
            call_id=call_id or "",
            status="completed" if response is not None else "in_progress",
            queries=list(queries),
        )

    def _server_tool_type(self, part) -> str | None:
        native = _field(part, "tool_call") or _field(part, "tool_response")
        return _enum_value(_field(native, "tool_type"))

    def _normalize_parts(self, parts: list) -> tuple[list[OutputType], dict[int, TextOutputItem]]:
        '''Turns a candidate's parts into canonical items, in order.

            Neighbouring text parts are one AssistantMessage and neighbouring thought parts one
            ReasoningOutputItem; raw keeps every native part, so replaying the output sends them unchanged.
            Also returns the text item of each text part, by part index, for grounding annotations.
        '''
        output: list[OutputType] = []
        text_items: dict[int, TextOutputItem] = {}
        search_calls: dict[str, WebSearchCallOutputItem] = {}

        for index, part in enumerate(parts):
            kind = self._part_kind(part)
            previous = output[-1] if output else None

            match kind:
                case "text":
                    text_item = TextOutputItem(raw=part, text=part.text)
                    text_items[index] = text_item
                    if isinstance(previous, AssistantMessage) and isinstance(previous.raw, list):
                        previous.raw.append(part)
                        previous.content = [*self._text_parts(previous), text_item]
                    else:
                        output.append(AssistantMessage(raw=[part], content=[text_item]))

                case "thought":
                    if isinstance(previous, ReasoningOutputItem) and isinstance(previous.raw, list):
                        previous.raw.append(part)
                        previous.text = f"{previous.text or ''}{part.text}"
                    else:
                        output.append(ReasoningOutputItem(raw=[part], text=part.text))

                case "thought_signature" if isinstance(previous, AssistantMessage | ReasoningOutputItem) and isinstance(previous.raw, list):
                    # a signature sent on its own part belongs with the parts before it
                    previous.raw.append(part)

                case "function_call":
                    part = self._with_call_id(part)
                    call = part.function_call
                    output.append(FunctionCallOutputItem(
                        raw=part,
                        call_id=call.id,
                        name=call.name or "",
                        arguments=dict(call.args or {}),
                    ))

                case "tool_call" if self._server_tool_type(part) == _WEB_SEARCH_TOOL_TYPE:
                    item = self._search_call_item(part, None)
                    search_calls[item.call_id] = item
                    output.append(item)

                case "tool_response" if self._server_tool_type(part) == _WEB_SEARCH_TOOL_TYPE:
                    call_id = _field(part.tool_response, "id") or ""
                    call = search_calls.get(call_id)
                    # a response directly after its call completes it; otherwise it stays its own item,
                    # so replaying the output keeps the native part order
                    if call is not None and previous is call:
                        output[-1] = self._search_call_item(call.raw[0], part)
                        search_calls[call_id] = output[-1]  # type: ignore[assignment]
                    else:
                        item = self._search_call_item(None, part)
                        if call is not None:
                            item.queries = call.queries
                        output.append(item)

                case "empty":
                    # the empty text part that ends a stream
                    continue

                case _:
                    # code execution, other server tools, inline data and anything newer pass through unchanged
                    provider_type = kind
                    if kind in ("tool_call", "tool_response"):
                        provider_type = f"{kind}:{self._server_tool_type(part)}"
                    output.append(ProviderOutputItem(provider_type=provider_type, raw=part))

        return output, text_items

    def _text_parts(self, message: AssistantMessage) -> list[TextOutputItem]:
        return message.content if isinstance(message.content, list) else [message.content]

    def _apply_grounding(self, output: list[OutputType], text_items: dict[int, TextOutputItem], grounding) -> None:
        '''Adds Google Search sources to the last search call, and citations to the text they support.

            Gemini sends grounding with the response that writes the answer. When a search and the answer are in
            different responses, e.g. the model searched and then called a function, the search call has no
            sources and the answer's citations carry them.
        '''
        if grounding is None:
            return

        chunks = grounding.grounding_chunks or []
        sources = [
            WebSource(url=chunk.web.uri, title=chunk.web.title)
            for chunk in chunks
            if chunk.web is not None and chunk.web.uri
        ]

        searches = [item for item in output if isinstance(item, WebSearchCallOutputItem) and item.status == "completed"]
        if searches and sources:
            # grounding covers the whole response; Gemini doesn't say which search found which page
            searches[-1].sources = sources

        all_text = [text for text in text_items.values()]
        for support in grounding.grounding_supports or []:
            segment = support.segment
            part_index = segment.part_index if segment is not None else None
            target = text_items.get(part_index) if part_index is not None else None
            if target is None:
                target = all_text[-1] if all_text else None
            if target is None:
                continue

            for chunk_index in support.grounding_chunk_indices or []:
                if chunk_index >= len(chunks):
                    continue
                web = chunks[chunk_index].web
                target.annotations.append(Annotation(
                    provider="google",
                    provider_type="grounding_support",
                    source=web.uri if web is not None else None,
                    title=web.title if web is not None else None,
                    cited_text=segment.text if segment is not None else None,
                    provider_metadata={
                        "start_index": segment.start_index if segment is not None else None,
                        "end_index": segment.end_index if segment is not None else None,
                        "part_index": part_index,
                        "confidence_scores": support.confidence_scores,
                    },
                ))

    def _normalize_usage(self, metadata, output: list[OutputType]) -> Usage | None:
        if metadata is None:
            return None

        prompt = metadata.prompt_token_count or 0
        tool_prompt = metadata.tool_use_prompt_token_count or 0
        candidates = metadata.candidates_token_count or 0
        thoughts = metadata.thoughts_token_count or 0

        # input_tokens counts the server tool results Gemini adds to the prompt, and output_tokens the thinking
        # tokens, as OpenAI counts them, so they add up to total_tokens
        input_tokens = prompt + tool_prompt
        output_tokens = candidates + thoughts

        server_tool_requests: dict[str, int] = {}
        for item in output:
            if isinstance(item, WebSearchCallOutputItem) and any(_field(part, "tool_call") for part in item.raw):
                server_tool_requests["web_search"] = server_tool_requests.get("web_search", 0) + 1

        return Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=metadata.total_token_count if metadata.total_token_count is not None else input_tokens + output_tokens,
            cached_input_tokens=metadata.cached_content_token_count,
            reasoning_tokens=metadata.thoughts_token_count,
            server_tool_requests=server_tool_requests or None,
        )

    def _normalize_status(self, finish_reason: str | None, blocked: bool) -> tuple[ResponseStatus | None, IncompleteReason | None]:
        if blocked:
            return ResponseStatus.INCOMPLETE, IncompleteReason.CONTENT_FILTER

        match finish_reason:
            case reason if reason in _COMPLETED_FINISH_REASONS:
                return ResponseStatus.COMPLETED, None
            case "MAX_TOKENS":
                return ResponseStatus.INCOMPLETE, IncompleteReason.MAX_TOKENS
            case "CONTINUATION":
                return ResponseStatus.INCOMPLETE, IncompleteReason.PAUSED
            case reason if reason in _FILTERED_FINISH_REASONS:
                return ResponseStatus.INCOMPLETE, IncompleteReason.CONTENT_FILTER
            case reason if reason in _FAILED_FINISH_REASONS:
                return ResponseStatus.FAILED, None
            case _:
                return None, None

    def _build_response(self, raw_response, parts: list | None = None, usage_metadata=None) -> GoogleResponse:
        '''Builds the canonical response. A stream passes the parts it joined and its last usage.'''
        candidate = raw_response.candidates[0] if raw_response.candidates else None

        if parts is None:
            parts = list(candidate.content.parts or []) if candidate is not None and candidate.content is not None else []

        if usage_metadata is None:
            usage_metadata = raw_response.usage_metadata

        output, text_items = self._normalize_parts(parts)
        self._apply_grounding(output, text_items, candidate.grounding_metadata if candidate is not None else None)

        finish_reason = _enum_value(candidate.finish_reason) if candidate is not None else None
        feedback = raw_response.prompt_feedback
        block_reason = _enum_value(feedback.block_reason) if feedback is not None else None
        blocked = candidate is None and block_reason is not None

        status, incomplete_reason = self._normalize_status(finish_reason, blocked)

        error = None
        if status is ResponseStatus.FAILED:
            error = ResponseError(message=(candidate.finish_message if candidate is not None else None) or finish_reason or "failed", code=finish_reason)
        elif blocked:
            error = ResponseError(message=(feedback.block_reason_message if feedback is not None else None) or f"The prompt was blocked: {block_reason}", code=block_reason)

        return GoogleResponse(
            id=raw_response.response_id or "",
            model=raw_response.model_version or "",
            status=status,
            incomplete_reason=incomplete_reason,
            finish_reason=finish_reason,
            output=output,
            usage=self._normalize_usage(usage_metadata, output),
            error=error,
            provider_usage=usage_metadata,
            raw_response=raw_response,
        )

    def _normalize_response(self, raw_response) -> GoogleResponse:
        return self._build_response(raw_response)

    # --- streaming --------------------------------------------------------

    def _join_chunk_part(self, state: _StreamState, part) -> bool:
        '''Adds a streamed part to the parts so far. Text chunks are joined onto the text part they continue.

            Returns whether the part continued the last part rather than starting a new one.
        '''
        kind = self._part_kind(part)
        last = state.parts[-1] if len(state.parts) > state.done_parts else None
        last_kind = self._part_kind(last) if last is not None else None

        # text continues a text part of the same kind; a chunk with a signature joins only an unsigned part
        if (
            kind in ("text", "thought", "empty", "thought_signature")
            and last_kind in ("text", "thought")
            and (kind in ("empty", "thought_signature") or kind == last_kind)
            and last is not None
            and not (part.thought_signature and last.thought_signature)
        ):
            update: dict[str, Any] = {"text": f"{last.text}{part.text or ''}"}
            if part.thought_signature:
                update["thought_signature"] = part.thought_signature
            state.parts[-1] = last.model_copy(update=update)
            return True

        state.parts.append(part)
        return False

    def _close_open_parts(self, state: _StreamState) -> Iterator[StreamEventUnion]:
        '''Reports the items made of the parts not yet reported, which can no longer change.'''
        parts = state.parts[state.done_parts:]
        if not parts:
            return

        items, _ = self._normalize_parts(parts)
        for item in items:
            yield OutputItemCompletedEvent(item=item, output_index=state.done_items)
            state.done_items += 1
        state.done_parts = len(state.parts)

    def _same_item(self, first, second) -> bool:
        first_kind, second_kind = self._part_kind(first), self._part_kind(second)
        if first_kind in ("text", "thought") and second_kind in (first_kind, "thought_signature"):
            return True
        return (
            first_kind == "tool_call"
            and second_kind == "tool_response"
            and _field(first.tool_call, "id") == _field(second.tool_response, "id")
        )

    def _chunk_events(self, chunk, state: _StreamState) -> Iterator[StreamEventUnion]:
        if not state.started:
            state.started = True
            yield ResponseStartedEvent(raw_event=chunk)

        state.response_id = chunk.response_id or state.response_id
        state.model = chunk.model_version or state.model
        state.last_chunk = chunk
        if chunk.usage_metadata is not None:
            state.usage_chunk = chunk.usage_metadata

        candidate = chunk.candidates[0] if chunk.candidates else None
        parts = list(candidate.content.parts or []) if candidate is not None and candidate.content is not None else []

        if candidate is not None:
            fields = {name: value for name, value in candidate if value is not None and name != "content"}
            state.candidate = state.candidate.model_copy(update=fields) if state.candidate is not None else candidate.model_copy(update={"content": None})
        if chunk.prompt_feedback is not None:
            state.prompt_feedback = chunk.prompt_feedback

        for part in parts:
            kind = self._part_kind(part)
            last = state.parts[-1] if len(state.parts) > state.done_parts else None
            starts_reasoning = kind == "thought" and (last is None or self._part_kind(last) != "thought")

            if kind == "empty":
                # the empty text part that ends a stream
                continue

            # a part that starts a new item closes the items before it
            if last is not None and not self._same_item(last, part):
                yield from self._close_open_parts(state)

            self._join_chunk_part(state, part)
            output_index = state.done_items

            match kind:
                case "thought":
                    if starts_reasoning:
                        yield ReasoningStartedEvent(output_index=output_index, raw_event=chunk)
                    if part.text:
                        yield ReasoningSummaryDeltaEvent(delta=part.text, output_index=output_index, raw_event=chunk)

                case "text" if part.text:
                    yield TextDeltaEvent(
                        delta=part.text,
                        provider="google",
                        response_id=state.response_id,
                        output_index=output_index,
                        raw_event=chunk,
                    )

                case "function_call":
                    # Gemini sends a function call whole, so its arguments arrive as one delta
                    part = self._with_call_id(part)
                    state.parts[-1] = part
                    yield ToolCallStartedEvent(
                        call_id=part.function_call.id,
                        name=part.function_call.name or "",
                        output_index=output_index,
                        raw_event=chunk,
                    )
                    yield FunctionCallArgumentDeltaEvent(
                        delta=json.dumps(part.function_call.args or {}),
                        output_index=output_index,
                        raw_event=chunk,
                    )

                case "tool_call":
                    tool_type = self._server_tool_type(part)
                    yield ServerToolCallStartedEvent(
                        call_id=_field(part.tool_call, "id") or "",
                        name=_SERVER_TOOL_NAMES.get(tool_type or "", (tool_type or "server_tool").lower()),
                        output_index=output_index,
                        raw_event=chunk,
                    )

            # text and reasoning may continue in the next chunk, and a search call waits for its response;
            # any other part is whole
            if kind not in ("text", "thought", "thought_signature", "tool_call"):
                yield from self._close_open_parts(state)

    def _completed_events(self, state: _StreamState) -> Iterator[StreamEventUnion]:
        yield from self._close_open_parts(state)

        if state.last_chunk is None:
            return

        merged = state.last_chunk.model_copy(update={
            "candidates": [state.candidate] if state.candidate is not None else None,
            "prompt_feedback": state.prompt_feedback,
        })
        response = self._build_response(merged, parts=state.parts, usage_metadata=state.usage_chunk)
        response.raw_response = state.last_chunk
        response.id = state.response_id or response.id
        response.model = state.model or response.model

        yield ResponseCompletedEvent(response=response, raw_event=state.last_chunk)

    # --- calls ------------------------------------------------------------

    def _response_error(self, exc) -> ResponseError:
        status = getattr(exc, "status", None)
        code = getattr(exc, "code", None)
        return ResponseError(
            message=getattr(exc, "message", None) or str(exc),
            code=status or (str(code) if code is not None else None),
        )

    def map_error(self, exc: BaseException) -> APIError | None:
        from google.genai import errors

        if not isinstance(exc, errors.APIError):
            return super().map_error(exc)

        error = exc.details.get("error") if isinstance(exc.details, dict) else None
        details = error.get("details") if isinstance(error, dict) else None
        reasons = {d.get("reason") for d in details or [] if isinstance(d, dict)}
        headers = getattr(exc.response, "headers", None)
        fields: dict[str, Any] = {
            "code": exc.status,
            "retry_after": retry_after_seconds(headers),
            "body": exc.details,
            "raw": exc,
        }
        message = exc.message or str(exc)
        status_code = exc.code if isinstance(exc.code, int) else None

        # Gemini rejects a bad or expired API key with 400 INVALID_ARGUMENT, not 401
        if any(isinstance(reason, str) and reason.startswith("API_KEY_") for reason in reasons):
            return AuthenticationError(message, provider=self.provider_name, status_code=status_code, **fields)
        if status_code is None:
            return APIError(message, provider=self.provider_name, **fields)
        return self._status_error(status_code, message, **fields)

    def generate_sync(self, request: Request) -> GoogleResponse:
        raw_response = self._client.models.generate_content(**self._build_request_kwargs(request))
        return self._normalize_response(raw_response)

    def generate_stream(self, request: Request) -> Iterator[StreamEventUnion]:
        from google.genai.errors import APIError

        kwargs = self._build_request_kwargs(request)
        state = _StreamState()

        try:
            for chunk in self._client.models.generate_content_stream(**kwargs):
                yield from self._chunk_events(chunk, state)
        except APIError as exc:
            if not state.started:
                # errors before the stream starts are raised, as on the other providers
                raise
            error = self._response_error(exc)
            yield ResponseFailedEvent(message=error.message, error=error, raw_event=exc)
            return

        yield from self._completed_events(state)
