# API reference

Everything listed as exported can be imported from the top-level package:

```python
from tessaract import (
    Tessaract,
    OpenAIProvider, AnthropicProvider,
    FunctionTool, InputSchema, Property,
    UserMessage, SystemPrompt, FunctionToolResult,
    ReasoningOptions, CacheOptions,
    DEFAULT_ANTHROPIC_MAX_TOKENS,
)
```

Other types can be imported from their modules, shown under each heading.

---

## Client

### `Tessaract`

`tessaract.client.Tessaract`

```python
Tessaract(providers: dict[str, OpenAIProvider | AnthropicProvider | GoogleProvider | OpenRouterProvider])
```

This creates a client and builds one adapter per registered provider. Any provider type without an adapter raises `NotImplementedError`.

#### `send()`

```python
send(
    model: str,
    input: str | list[str | InputType | OutputItem | AssistantMessage],
    stream: bool = False,
    reasoning: ReasoningOptions | None = None,
    tools: list[FunctionTool] | None = None,
    request_options: dict[str, Any] | None = None,
    max_tokens: int | None = None,
    instructions: str | None = None,
    cache: CacheOptions | None = None,
) -> Response | Iterator[StreamEventUnion]
```

| Parameter | Description |
| --- | --- |
| `model` | `"<prefix>/<model-name>"`. The prefix selects the provider, and the model name is **everything** after the first `/`, so `"oai/org/model"` sends `"org/model"`. |
| `input` | A prompt string, or a history list. Strings become `UserMessage`s, and output items are replayed from `.raw`. Output items from another provider are converted, with a `HistoryConversionWarning`; see [History from another provider](#history-from-another-provider). |
| `stream` | If `False`, returns a `Response`. If `True`, returns `Iterator[StreamEventUnion]`. |
| `reasoning` | See [`ReasoningOptions`](#reasoningoptions). |
| `tools` | See [`FunctionTool`](#functiontool). |
| `request_options` | Native request parameters merged into the provider call. Canonical parameters take precedence. |
| `max_tokens` | Maximum output tokens. OpenAI and OpenRouter: `max_output_tokens`, left out when `None`. Gemini: `max_output_tokens`. Anthropic: `max_tokens`, defaulting to `DEFAULT_ANTHROPIC_MAX_TOKENS` (16,000) when `None`; setting it explicitly is recommended. |
| `instructions` | System instructions. OpenAI and OpenRouter: the native `instructions` parameter. Anthropic: the first `system` block. Gemini: the first part of `system_instruction`. |
| `cache` | See [`CacheOptions`](#cacheoptions). |

**Raises:**

- `ValueError` if `model` isn't `"<prefix>/<model-name>"`, or if the prefix isn't registered
- `TypeError` if an item in `input` has an unsupported type
- `HistoryConversionError` if `input` has a call from another provider, answered by your code, with no portable form. Every call type Tessaract has today converts, so this is kept for future ones
- `ValueError` if a canonical value can't be used by the provider, such as `mode="pro"` on Anthropic
- a [`tessaract.APIError`](#errors) subclass when the provider request fails, such as `AuthenticationError` or `RateLimitError`, on every provider

---

## Providers

### `Provider`

`tessaract.providers.Provider`

This is the base dataclass for providers.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `api_key` | `str \| None` | `None` | Falls back to the provider's environment variable |
| `base_url` | `str \| None` | `None` | API base URL |
| `timeout` | `float \| None` | `None` | Request timeout in seconds |
| `max_retries` | `int \| None` | `None` | SDK retry count |
| `default_headers` | `dict[str, str] \| None` | `None` | Headers sent with every request |
| `default_query` | `dict[str, object] \| None` | `None` | Query parameters sent with every request |
| `provider_args` | `dict` | `{}` | Extra keyword arguments for the SDK client constructor. These override the fields above. |

Fields left as `None` aren't passed to the SDK, so the SDK's own defaults apply.

### `OpenAIProvider`

`tessaract.OpenAIProvider`

```python
OpenAIProvider(api_key="sk-...", base_url=..., timeout=..., provider_args={"organization": ...})
```

This creates an `openai.OpenAI` client from the fields that are set, plus `provider_args`. The `.client` property returns that SDK client. If `api_key` is `None`, it reads `OPENAI_API_KEY`.

**Raises:** `ImportError` if the `openai` package isn't installed, and `ValueError` if no API key is found.

### `AnthropicProvider`

`tessaract.AnthropicProvider`

```python
AnthropicProvider(api_key="sk-ant-...", base_url=..., timeout=..., provider_args={...})
```

This creates an `anthropic.Anthropic` client from the fields that are set, plus `provider_args`. The `.client` property returns that SDK client. If `api_key` is `None`, it reads `ANTHROPIC_API_KEY`.

### `DEFAULT_ANTHROPIC_MAX_TOKENS`

`tessaract.DEFAULT_ANTHROPIC_MAX_TOKENS` (`16_000`). The `max_tokens` the Anthropic adapter sends when `send()` gets `max_tokens=None`. A thinking `budget` must be less than the `max_tokens` that's sent.

**Raises:** `ImportError` if the `anthropic` package isn't installed, and `ValueError` if no API key is found.

### `OpenRouterProvider`

`tessaract.OpenRouterProvider`

```python
OpenRouterProvider(api_key="sk-or-...", app_url="https://myapp.example", app_title="My App")
```

This creates an `openrouter.OpenRouter` client. If `api_key` is `None`, it reads `OPENROUTER_API_KEY`. Register it under a prefix and keep OpenRouter's own model IDs after it: `"or/anthropic/claude-sonnet-5.5"` sends `anthropic/claude-sonnet-5.5`, since only the first `/` separates the prefix.

The OpenRouter SDK takes different arguments from the other SDKs, so the typed fields are translated:

| Field | Sent to the SDK as |
| --- | --- |
| `base_url` | `server_url` |
| `timeout` (seconds) | `timeout_ms`. Defaults to 10 minutes (`DEFAULT_OPENROUTER_TIMEOUT`), like the OpenAI and Anthropic SDKs, unless `provider_args` sets `timeout_ms` or passes your own `client`, whose timeout is used. The SDK's own default is httpx's 5 seconds, too short for most non-streamed responses |
| `max_retries` | Only `0` is accepted, which turns retries off. The SDK retries with a time-based backoff, so pass `provider_args={"retry_config": RetryConfig(...)}` to change it. |
| `default_headers`, `default_query` | Set on the `httpx.Client` the provider builds. They can't be combined with your own `client` in `provider_args`. |
| `app_url`, `app_title` | `http_referer` and `x_open_router_title`, OpenRouter's app attribution headers |

`request_options` are keyword arguments of the SDK's `responses.send()`, such as `provider` (routing preferences), `models` (fallbacks) or `plugins`. `WebSearchTool` and a `ShellTool` with a `ContainerEnvironment` map to OpenRouter's server tools. `ComputerUseTool` and a local `ShellTool` raise `UnsupportedToolOptionError`, since OpenRouter has no native equivalent. `CacheOptions` is sent as a top-level `cache_control` (or `prompt_cache_options` with `mode="explicit"`) and `prompt_cache_key`, and `cache=True` on a message or function result as a `prompt_cache_breakpoint` on its last `input_text` part; tool `cache` is ignored. See [OpenRouter caching](getting-started.md#openrouter-caching). `ProviderTool(provider="openrouter", ...)` definitions are sent unchanged.

Responses are `OpenRouterResponse`s. `response.cost` is what OpenRouter charged for the request, when it reports it.

**Raises:** `ImportError` if the `openrouter` package isn't installed, and `ValueError` if no API key is found or `max_retries` isn't `0`.

### `GoogleProvider`

`tessaract.GoogleProvider`

```python
GoogleProvider(api_key="...")                       # Gemini Developer API
GoogleProvider(provider_args={"vertexai": True, "project": "my-project", "location": "global"})  # Gemini Enterprise
```

This creates a `google.genai.Client`. If `api_key` is `None`, it reads `GOOGLE_API_KEY`, then `GEMINI_API_KEY`. With `vertexai=True` in `provider_args` it uses your Google Cloud credentials and needs no key. Register it under a prefix, e.g. `Tessaract(providers={"g": GoogleProvider()})` and `model="g/gemini-4-neon"`.

The Gen AI SDK takes its HTTP settings as `http_options`, so the typed fields are translated:

| Field | Sent to the SDK as |
| --- | --- |
| `base_url`, `default_headers` | `http_options.base_url` and `http_options.headers` |
| `timeout` (seconds) | `http_options.timeout`, in milliseconds |
| `max_retries` | `http_options.retry_options.attempts`, which counts the first request, so `max_retries + 1` |
| `default_query` | `http_options.client_args.params`, query parameters on the HTTP client |

An `http_options` in `provider_args` is merged in, its fields winning.

Requests go to `models.generate_content`. `request_options` are `GenerateContentConfig` fields, such as `temperature`, `safety_settings` or `cached_content`; the typed parameters win, and a `tool_config` is merged with the one Tessaract sets. `instructions` and `SystemPrompt`s become `system_instruction`, and `max_tokens` is sent as `max_output_tokens`.

- **Reasoning:** `effort` is sent as `thinking_config.thinking_level` (`"minimal"` to `"extra_high"`, which is `XHIGH`), or `budget` as `thinking_budget`; not both. `effort="none"` or `mode="disabled"` send a budget of 0. Any `summary` except `"omitted"` sets `include_thoughts`, which returns thought summaries as `ReasoningOutputItem`s.
- **Thought signatures:** Gemini signs parts of its output, and the signatures must be sent back. Every output item keeps its native parts in `raw`, so replaying `response.output` sends them unchanged.
- **Function tools** are sent as one tool with `function_declarations`, their parameters as JSON Schema. Gemini has no strict mode, so `strict` isn't sent. A `FunctionToolResult` is sent as a `function_response` with the call's name, taken from the call in the history; a `dict` result is sent as is, anything else as `{"output": result}`, and `is_error=True` as `{"error": result}`.
- **`WebSearchTool`** maps to Grounding with Google Search, and asks for `include_server_side_tool_invocations` so each search comes back as a `WebSearchCallOutputItem`. `blocked_domains` (sent as `exclude_domains`) needs Gemini Enterprise; `max_uses`, `allowed_domains` and `user_location` raise `UnsupportedToolOptionError`.
- **`ComputerUseTool` and `ShellTool`** raise `UnsupportedToolOptionError`. Gemini's code execution runs Python, not shell commands: send it with `ProviderTool(provider="google", definition={"code_execution": {}})`. Its parts come back as `ProviderOutputItem`s with `provider_type` `"executable_code"` and `"code_execution_result"`.
- **Caching:** Gemini caches prompt prefixes automatically, so `CacheOptions` and `cache=True` are ignored. Pass an explicit cache as `request_options={"cached_content": name}`.

Responses are `GoogleResponse`s, with the candidate's `finish_reason`. `usage.input_tokens` includes the server tool results Gemini adds to the prompt (`tool_use_prompt_token_count`), and `usage.output_tokens` includes the thinking tokens, so they add up to `total_tokens`.

**Raises:** `ImportError` if the `google-genai` package isn't installed, and `ValueError` if no API key is found and `vertexai` isn't set.

---

## Requests

### `ReasoningOptions`

`tessaract.ReasoningOptions` (a dataclass)

| Field | Type | Default |
| --- | --- | --- |
| `effort` | `"none" \| "minimal" \| "low" \| "medium" \| "high" \| "extra_high" \| "max" \| None` | `None` |
| `summary` | `"concise" \| "auto" \| "detailed" \| "omitted" \| "updates" \| None` | `None` |
| `mode` | `"standard" \| "pro" \| "enabled" \| "adaptive" \| "between_tools" \| "disabled" \| None` | `None` |
| `budget` | `int \| None` | `None` |
| `native_options` | `dict \| None` | `None` |

See [Reasoning](reasoning.md).

### `CacheOptions`

`tessaract.CacheOptions` (a dataclass)

| Field | Type | Default | OpenAI | Anthropic |
| --- | --- | --- | --- | --- |
| `mode` | `"implicit" \| "explicit" \| None` | `None` | `prompt_cache_options.mode`; `gpt-5.6`+ only, older models only cache automatically | `"explicit"` leaves out the top-level `cache_control` |
| `retention` | `"short" \| "long" \| None` | `None` | Ignored | `ttl`: `"5m"` / `"1h"`, on the automatic breakpoint and on breakpoints without their own `ttl` |
| `key` | `str \| None` | `None` | `prompt_cache_key` | Ignored |

On Anthropic, passing any `CacheOptions` except `mode="explicit"` sends a top-level `cache_control`, which turns on automatic caching. OpenRouter maps them as described in [OpenRouter caching](getting-started.md#openrouter-caching). OpenAI caches automatically, so only `mode` and `key` are sent there, and `mode` only works on `gpt-5.6` and later; OpenAI's lifetime fields differ by model, so set them in `request_options` if you need them. Fields left as `None` are not sent. The typed values take precedence over the same keys in `request_options`. See [Prompt caching](getting-started.md#prompt-caching).

### `Request`

`tessaract.types.request.Request` (a dataclass)

This is the internal canonical request that `send()` builds and passes to an adapter. You only need it if you're writing an adapter.

| Field | Type |
| --- | --- |
| `model` | `str` (without the prefix) |
| `input` | `list`, already converted to native items |
| `instructions` | `str \| None`, from `send(instructions=...)` |
| `tools` | `list[FunctionTool] \| None` |
| `reasoning` | `ReasoningOptions \| None` |
| `cache` | `CacheOptions \| None` |
| `stream` | `bool` |
| `provider_options` | `dict \| None` |
| `max_tokens` | `int \| None` |

---

## Tools

### `FunctionTool`

`tessaract.FunctionTool` (a Pydantic model)

| Field | Type | Default |
| --- | --- | --- |
| `name` | `str` | required |
| `description` | `str` | required |
| `input_schema` | `InputSchema \| None` | `None` |
| `strict` | `bool \| None` | `None` (both adapters treat it as `True`) |
| `cache` | `bool` | `False`. Anthropic: `cache_control` on the tool definition. Ignored on OpenAI. |
| `provider_options` | `dict[str, Any]` | `{}` |

### `InputSchema`

`tessaract.InputSchema` (a Pydantic model with strict validation)

| Field | Type | Default |
| --- | --- | --- |
| `type` | `"object"` | `"object"` |
| `properties` | `dict[str, Property]` | `{}` |
| `required` | `list[str]` | `[]` |
| `additionalProperties` | `bool \| None` | `None`, and left out of serialization when `None` |

Validation raises `ValueError` if `required` names a property that isn't in `properties`.

### `Property`

`tessaract.Property` (a Pydantic model)

| Field | Type |
| --- | --- |
| `type` | `"string" \| "number" \| "integer" \| "boolean" \| "array" \| "object" \| "null"`, or a list of these, e.g. `["string", "null"]` |
| `description` | `str \| None` |
| `enum` | `list \| None` |
| `items` | `Property \| None` (for `"array"` only) |
| `properties` | `dict[str, Property] \| None` (for `"object"` only) |
| `required` | `list[str] \| None` (for `"object"` only) |
| `additionalProperties` | `bool \| None` (for `"object"` only; the OpenAI adapter sends `False` when it's `None`) |

Validation raises `ValueError` if `items` is set on a non-array type, if the object fields are set on a non-object type, or if `required` names an undefined property.

### `WebSearchTool`

`tessaract.WebSearchTool` (a Pydantic model). A web search the provider runs. See [Server tools](tool-calling.md#server-tools).

| Field | Type | Default |
| --- | --- | --- |
| `max_uses` | `int \| None` (at least 1) | `None`. Anthropic only |
| `allowed_domains` | `list[str] \| None` | `None` |
| `blocked_domains` | `list[str] \| None` | `None`. Anthropic only; cannot be combined with `allowed_domains` |
| `user_location` | `UserLocation \| None` | `None` |
| `cache` | `bool` | `False`. Anthropic: `cache_control` on the tool definition. Ignored on OpenAI |
| `provider_options` | `dict[str, Any]` | `{}`. Native tool fields; `"type"` pins the native tool version |

### `UserLocation`

`tessaract.UserLocation` (a Pydantic model): `city`, `region`, `country` (a two-letter ISO code), `timezone` (an IANA timezone), all `str | None`. Both adapters send it as an `approximate` location.

### `ProviderTool`

`tessaract.ProviderTool` (a Pydantic model). A native tool definition, sent unchanged.

| Field | Type |
| --- | --- |
| `provider` | `"openai" \| "anthropic" \| "google" \| "openrouter"`: the provider the definition was written for. Sending it to another provider raises `ValueError` |
| `definition` | `dict[str, Any]` |

### `ComputerUseTool`

`tessaract.ComputerUseTool` (a Pydantic model). Lets the model control a computer your code runs. See [Computer use](tool-calling.md#computer-use).

| Field | Type | Default |
| --- | --- | --- |
| `cache` | `bool` | `False`. Anthropic: `cache_control` on the tool definition. Ignored on OpenAI |
| `provider_options` | `dict[str, Any]` | `{}`. Native tool fields, e.g. Anthropic `configs` |

### `ShellTool`

`tessaract.ShellTool` (a Pydantic model). Lets the model run shell commands, in your environment or in a container the provider manages. See [Shell](tool-calling.md#shell).

| Field | Type | Default |
| --- | --- | --- |
| `environment` | `"local" \| ContainerEnvironment` | `"local"`: your code runs the commands. A `ContainerEnvironment` lets the provider run them: OpenAI's hosted shell, Anthropic's code execution tool |
| `cache` | `bool` | `False`. Anthropic: `cache_control` on the tool definition. Ignored on OpenAI |
| `provider_options` | `dict[str, Any]` | `{}`. Native tool fields; on OpenAI, the fields of `environment` are merged into the environment |

### `ContainerEnvironment`

`tessaract.ContainerEnvironment` (a Pydantic model). A container the provider manages. See [Provider-managed shell](tool-calling.md#provider-managed-shell).

| Field | Type | Default |
| --- | --- | --- |
| `container_id` | `str \| None` | `None`. Reuse an existing container; cannot be combined with the fields below |
| `file_ids` | `list[str] \| None` | `None` |
| `memory_limit` | `"1g" \| "4g" \| "16g" \| "64g" \| None` | `None`. OpenAI only |
| `allowed_domains` | `list[str] \| None` | `None`. OpenAI only; cannot be combined with `network_disabled` |
| `network_disabled` | `bool` | `False`. Anthropic containers never have network access |
| `provider_options` | `dict[str, Any]` | `{}`. Native fields, e.g. `skills`: merged into OpenAI's environment, sent as Anthropic's top-level `container` object |

### `Tool`

`tessaract.Tool` is `FunctionTool | WebSearchTool | ComputerUseTool | ShellTool | ProviderTool`, the type `send(tools=...)` accepts as a sequence.

### `UnsupportedToolOptionError`

`tessaract.UnsupportedToolOptionError`, a `ValueError` (and a `TessaractError`) raised when a canonical tool option has no equivalent on the target provider, such as `WebSearchTool(max_uses=...)` on OpenAI.

See [Tool calling](tool-calling.md).

---

## Errors

`tessaract.errors`, all exported from `tessaract`. When a provider request fails, `send` raises an `APIError` subclass in place of the provider SDK's exception, so one `except` clause handles every provider. The SDK's exception is in `raw` and is the error's `__cause__`. Errors in your own input, such as an unregistered prefix, are still `ValueError` or `TypeError`.

```python
import time
from tessaract import APIError, AuthenticationError, RateLimitError

try:
    response = client.send(model="g/gemini-4-neon", input=history)
except RateLimitError as error:
    time.sleep(error.retry_after or 10)
except AuthenticationError:
    raise SystemExit("Check your API key.")
except APIError as error:
    print(error.provider, error.status_code, error.code, error.message)
```

| Attribute | Description |
| --- | --- |
| `message` | The provider's error message |
| `provider` | `"openai"`, `"anthropic"`, `"google"` or `"openrouter"` |
| `status_code` | The HTTP status, or `None` when no response came back |
| `code` | The provider's error code or type, e.g. `"rate_limit_error"` (Anthropic), `"context_length_exceeded"` (OpenAI), `"RESOURCE_EXHAUSTED"` (Google) |
| `request_id` | The provider's request ID, when it sends one |
| `retry_after` | Seconds to wait before retrying, from the `Retry-After` header, when sent |
| `retryable` | `True` for connection errors, timeouts, 408, 409, 429 and 5xx |
| `body` | The error response body, decoded from JSON when possible |
| `raw` | The provider SDK's exception |

| Error | Raised for |
| --- | --- |
| `TessaractError` | Base class of every Tessaract error |
| `UnsupportedToolOptionError` | A tool option the provider has no equivalent for (also a `ValueError`); raised before any request |
| `HistoryConversionError` | The input has a call from another provider with no portable form (also a `ValueError`); raised before any request. No call type Tessaract has today raises it. See [History from another provider](#history-from-another-provider) |
| `APIError` | Any failed provider request |
| `APIConnectionError` | No response: the connection failed or dropped |
| `APITimeoutError` | The request timed out (an `APIConnectionError`) |
| `APIStatusError` | An HTTP error response; the classes below name the common statuses |
| `BadRequestError` | 400 |
| `AuthenticationError` | 401, and Gemini's 400 for an invalid or expired API key |
| `PaymentRequiredError` | 402: no credits left (OpenRouter) |
| `PermissionDeniedError` | 403 |
| `NotFoundError` | 404, e.g. an unknown model |
| `ConflictError` | 409 |
| `RequestTooLargeError` | 413 |
| `UnprocessableEntityError` | 422 |
| `RateLimitError` | 429 |
| `InternalServerError` | 5xx |
| `OverloadedError` | 503 and 529 (an `InternalServerError`) |

The SDKs retry some failures before Tessaract sees them; set `max_retries` on the provider to change that. In a stream, a request that fails before it starts raises while you iterate; an error the provider reports inside a started stream is a `response.failed` event.

---

## Saving history

`tessaract.dump_history(history)` returns a history as JSON-serializable data, and `tessaract.load_history(data)` rebuilds it, so you can store a conversation and resume it later, even between a function call and its result:

```python
import json
from tessaract import dump_history, load_history

with open("chat.json", "w") as f:
    json.dump(dump_history(history), f)

with open("chat.json") as f:
    history = load_history(json.load(f))
```

Every item is kept, with its provider-native `raw` payload and the `provider` that produced it: reasoning, encrypted content, IDs and Gemini thought signatures replay as before. After loading, `raw` holds that payload as a dict (or a list of dicts) in the shape the provider's API accepts, instead of an SDK object. Bytes, such as a screenshot, are saved as base64. A loaded history can be sent to another provider too, as described below.

---

## History from another provider

You can send a history to a different provider than the one that produced it, for example to start a task on Gemini and finish it with an open model on OpenRouter. Native payloads only work on the provider that produced them, so `send` compares each output item's `provider` with the provider the request goes to, and converts the items that don't match:

| Item from another provider | Sent as |
| --- | --- |
| `AssistantMessage`, `TextOutputItem`, and a `ProviderOutputItem` holding an OpenAI or OpenRouter message (one with a refusal) | An assistant message with the text only, refusals included. Annotations and native fields are left out |
| `FunctionCallOutputItem` | A native function call built from `call_id`, `name` and `arguments`. On Gemini it gets the placeholder thought signature Google documents for calls Gemini didn't make |
| `ReasoningOutputItem` | Left out. Reasoning is encrypted or signed for the provider that produced it |
| `WebSearchCallOutputItem`, a `ShellCallOutputItem` with `executed_by="provider"`, any other `ProviderOutputItem` | Left out. The provider ran these itself, and no other provider can read them. Messages that used their results are still sent |
| `ShellCallOutputItem` with `executed_by="client"` (a local `ShellTool`) | A shell call with the same `call_id`, and the `ShellToolResult` that answers it later in the input in the same form. When the target has a client shell and `tools` has a local `ShellTool`, it's that provider's own call: an OpenAI `shell_call`, or an Anthropic `bash` `tool_use` (several OpenAI commands go on separate lines of one command). Otherwise, and always on Gemini and OpenRouter, which have no client shell, it's a call to a function named `shell` with `{"commands": [...]}` (`{"restart": true}` for an Anthropic restart, which OpenAI's `shell_call` can't express), and its result is that function's result: one `{"stdout", "stderr", "exit_code"}` object per command (`"timed_out": true` instead of an exit code for a command that timed out). An Anthropic result with `is_error` becomes a failed command on OpenAI, which has no error flag |
| `ComputerCallOutputItem` | A computer call with the same `call_id`, and the `ComputerToolResult` that answers it later in the input in the same form; see [Computer use calls](#computer-use-calls) |

Your own input items (`UserMessage`, `SystemPrompt`, `FunctionToolResult`) are canonical and need no conversion, apart from a `ShellToolResult` or `ComputerToolResult` that answers a converted call, as above. Items whose `provider` is `None`, and items from the provider the request goes to, are replayed natively, so a mixed history keeps everything it can: switch back to the first provider and its own reasoning and signatures are sent again.

Whenever it converts something, `send` issues a `tessaract.HistoryConversionWarning` (a `UserWarning`) that names the providers and counts what was converted and what was left out:

```text
HistoryConversionWarning: The input has items from google; they were converted for openrouter. Sent in a
portable form: 2 computer_call, 2 function_call, 1 message, 1 shell_call. Left out, since only the provider
that produced them can read them: 3 reasoning. See tessaract.HistoryConversionWarning.
```

Python shows a warning once per call site by default. Use the `warnings` module to change that:

```python
import warnings
import tessaract

warnings.simplefilter("error", tessaract.HistoryConversionWarning)   # refuse: raise instead of converting
warnings.simplefilter("ignore", tessaract.HistoryConversionWarning)  # convert silently
```

As an error, the warning is raised before any request is sent. The model on the new provider doesn't see the earlier reasoning, and the converted turns aren't in the provider's prompt cache, so the first request after a switch can cost more.

### Computer use calls

A computer use agent can switch providers mid-conversation. Each `ComputerCallOutputItem` from another provider keeps its `call_id`, and the `ComputerToolResult` that answers it is sent in the same form as the call. Each call is converted on its own, so calls in one turn can end up in different forms.

| Target | With a `ComputerUseTool` in `tools`, when every action fits | Otherwise |
| --- | --- | --- |
| OpenAI | A `computer_call` with the actions batched, `pending_safety_checks: []` and an item `id` of `cu_<call_id>`, answered by a `computer_call_output`. Only when the result is a screenshot alone: a result without one, with `is_error`, or with `output` text uses the function form | Function form |
| Anthropic | One computer toolset `tool_use` block per action. A single action keeps the `call_id`; a batch of OpenAI actions is split into blocks with ids `<call_id>_0`, `<call_id>_1`, …, every block but the last is answered `"OK"`, and the last gets the result's screenshot, `output` and `is_error`. A batch with a `screenshot` action before its last action uses the function form, since that action's result needs an image | Function form |
| Gemini, OpenRouter | — (no canonical computer use) | Function form |

In the function form, the call is a call to a function named `computer` with `{"actions": [...]}`, each action as its canonical JSON (for example `{"type": "click", "x": 10, "y": 20, "button": "left", "clicks": 1, "modifiers": []}`). Its result holds the result's `output`, or `"OK"` (`"The computer actions failed."` with `is_error`) when it's empty, and the screenshot as an image: an `input_image` part on OpenAI and OpenRouter, an `image` block on Anthropic, and inline data in the `function_response` parts on Gemini. On OpenAI and OpenRouter, which have no error flag on function results, an error with a screenshot is said in the text (`"Error: ..."`).

Actions with no native equivalent send the whole call in the function form. OpenAI has no `hold_key`, `zoom`, `cursor_position`, `mouse_down` or `mouse_up`, no triple click, and needs coordinates for clicks and scrolls. Anthropic's toolset has no `back` or `forward` click and no drag through more than two points. Some actions are adjusted to fit:

- **Scrolls** are converted between Anthropic's wheel clicks and OpenAI's pixels at 100 pixels a click (at least one click). An OpenAI scroll on both axes becomes two Anthropic scrolls.
- **Key presses** repeated `n` times become `n` OpenAI `keypress` actions. Key names are sent as the source provider wrote them (`"Return"` or `"ENTER"`).
- **Waits** from OpenAI have no length; on Anthropic they last 2 seconds.
- **Coordinates** aren't scaled. They're in the pixel space of the screenshots your code returns, which doesn't change when the conversation moves, so keep the same screen size on both providers.
- **Safety checks** OpenAI asked for are left out, along with the result's `acknowledged_safety_checks` and `provider_options`, which were written for the first provider. Your code confirmed the checks, or not, before it ran the call.
- `provider_action` actions (`ProviderComputerAction`) have no native equivalent on another provider and use the function form.

---

## Input items

`tessaract.types.input_types`. Every input item subclasses `InputType` and implements `raw(adapter)`, which returns the provider-native form.

### `UserMessage`

| Field | Type | Default |
| --- | --- | --- |
| `role` | `"user"` | `"user"` |
| `content` | `str \| list[dict]` | required |
| `cache` | `bool` | `False`. Puts a cache breakpoint on the last content part. On OpenAI, needs `gpt-5.6` or later. |

`content` can be a list of native content parts, such as OpenAI `input_text` / `input_image` dicts, for multimodal input.

### `SystemPrompt`

| Field | Type | Default |
| --- | --- | --- |
| `role` | `"system"` | `"system"` |
| `content` | `str \| list[dict]` | required |
| `cache` | `bool` | `False`. Puts a cache breakpoint on the last content part. On OpenAI, needs `gpt-5.6` or later. |

Use `SystemPrompt(content="...")` in an input list to provide system instructions. It is mapped to an OpenAI input message with the `system` role, and moved to Anthropic's top-level `system` parameter.

### `ComputerToolResult`

`tessaract.ComputerToolResult`, the result of a `ComputerCallOutputItem`.

| Field | Type | Default |
| --- | --- | --- |
| `call_id` | `str` | required |
| `screenshot` | `bytes \| None` | `None`. PNG bytes. Required on OpenAI; on Anthropic, needed for `screenshot` and `zoom` actions |
| `output` | `str \| None` | `None`. Text for the model (Anthropic); `"OK"` is sent when there is no screenshot or output. Ignored on OpenAI |
| `is_error` | `bool` | `False`. Anthropic only; raises `UnsupportedToolOptionError` on OpenAI |
| `acknowledged_safety_checks` | `list[SafetyCheck]` | `[]` (OpenAI) |
| `cache` | `bool` | `False`. Anthropic only |
| `provider_options` | `dict[str, Any]` | `{}` |

### `ShellToolResult`

`tessaract.ShellToolResult`, the result of a `ShellCallOutputItem`.

| Field | Type | Default |
| --- | --- | --- |
| `call_id` | `str` | required |
| `output` | `list[ShellCommandOutput]` | `[]`: one per command, in order. Empty answers an Anthropic restart |
| `max_output_length` | `int \| None` | `None`. Pass the call's value back (OpenAI) |
| `is_error` | `bool` | `False`. Anthropic only; raises `UnsupportedToolOptionError` on OpenAI |
| `cache` | `bool` | `False`. Anthropic only |
| `provider_options` | `dict[str, Any]` | `{}` |

`tessaract.ShellCommandOutput` has `stdout: str = ""`, `stderr: str = ""`, `exit_code: int = 0` and `timed_out: bool = False` (`exit_code` is ignored when it is `True`).

### `ProviderToolResult`

`tessaract.ProviderToolResult`, a native input item sent unchanged: `provider` (`"openai"`, `"anthropic"`, `"google"` or `"openrouter"`) and `item: dict`. On Anthropic, an item without a `role` is sent as a content block in a user turn; on Gemini, as a part in a user turn. Sending it to another provider raises `ValueError`.

### `FunctionToolResult`

| Field | Type | Default |
| --- | --- | --- |
| `type` | `"function_tool_result"` | `"function_tool_result"` |
| `call_id` | `str` | required |
| `result` | `Any` | required. Strings are sent as-is, and other values are JSON-encoded. |
| `is_error` | `bool` | `False`. When `True`, OpenAI receives `{"error": result}`, and Anthropic receives `"is_error": true`. |
| `cache` | `bool` | `False`. Puts a cache breakpoint on the result. On OpenAI, needs `gpt-5.6` or later. |
| `provider_options` | `dict[str, Any]` | `{}`. Extra native fields merged into the result block, such as Anthropic `cache_control`. |

---

## Responses

### `Response`

`tessaract.types.response.Response` (a dataclass). The OpenAI adapter returns the subclass `OpenAIResponse`, and the Anthropic adapter returns `AnthropicResponse`.

| Field / property | Type | Description |
| --- | --- | --- |
| `id` | `str` | Provider response ID |
| `model` | `str` | Model name |
| `provider` | `"openai" \| "anthropic" \| "google" \| "openrouter" \| None` | Which provider produced the response |
| `status` | `ResponseStatus \| None` | Canonical status: `"completed"` when the model finished its turn (including when it stops to call tools), `"incomplete"` when the output stopped early. `None` when the provider reports nothing Tessaract can map |
| `incomplete_reason` | `IncompleteReason \| None` | Why the response is incomplete. `None` unless `status` is `"incomplete"`, and also `None` when the provider gives no reason |
| `output` | `list[OutputType]` | Typed output items, in order |
| `usage` | `Usage \| None` | Normalized token counts when the provider reports usage |
| `error` | `ResponseError \| None` | Set if the provider reports an error |
| `container_id` | `str \| None` | The provider container the response's shell calls ran in; pass it to `ContainerEnvironment(container_id=...)` to reuse it |
| `raw_response` | `Any` | The native SDK response object |
| `output_text` *(property)* | `str` | All assistant message text joined together |
| `response_id` *(property)* | `str` | An alias for `id` |

`Usage` includes `input_tokens`, `output_tokens`, `total_tokens`, `cached_input_tokens`, `cache_write_input_tokens`, `reasoning_tokens`, and `server_tool_requests` (server tool calls by tool name, e.g. `{"web_search": 2}`, or `None` when no server tools ran). The detail fields are `None` when the provider does not report them. `OpenAIResponse.provider_usage` holds the native OpenAI SDK usage object, or `None` when usage is unavailable. Completed streaming responses expose both fields through `ResponseCompletedEvent.response`.

`OpenAIResponse` takes `status` from OpenAI's response status, and `incomplete_reason` from `incomplete_details.reason`. `OpenAIResponse.input_tokens` and `OpenAIResponse.cached_input_tokens` provide direct access to the corresponding normalized usage counts. Each returns `None` when usage is unavailable; `cached_input_tokens` is also `None` when the provider does not report that detail.

`AnthropicResponse` adds `stop_reason` (a `StopReason`, or the raw string for a stop reason Tessaract doesn't know yet). Anthropic has no response status, so `status` and `incomplete_reason` are derived from `stop_reason`:

| `stop_reason` | `status` | `incomplete_reason` |
| --- | --- | --- |
| `end_turn`, `stop_sequence`, `tool_use` | `completed` | `None` |
| `max_tokens` | `incomplete` | `max_tokens` |
| `model_context_window_exceeded` | `incomplete` | `context_window` |
| `refusal` | `incomplete` | `content_filter` |
| `pause_turn`, `compaction` | `incomplete` | `paused` |
| unknown or `None` | `None` | `None` |

`stop_reason` stays available for detail that `status` doesn't carry, such as whether the model stopped to call a tool. `AnthropicResponse` also has `provider_usage` holds the native Anthropic `Usage`. Its normalized `input_tokens` includes cache reads and cache writes, so it means the same as OpenAI's; `provider_usage.input_tokens` is Anthropic's uncached count. `cached_input_tokens` is Anthropic's `cache_read_input_tokens`, `cache_write_input_tokens` is `cache_creation_input_tokens`, and `reasoning_tokens` is the thinking token count when Anthropic reports it. `AnthropicResponse` has the same `input_tokens` and `cached_input_tokens` properties as `OpenAIResponse`.

`status` and `incomplete_reason` are on every `Response`. `send()` is typed to return `Response`, so use `isinstance(response, AnthropicResponse)` (or `OpenAIResponse`) before reading provider-specific fields such as `stop_reason`. Both classes are in `tessaract.types.response`.

### `StopReason`

A `str` enum with the values `end_turn`, `max_tokens`, `stop_sequence`, `tool_use`, `pause_turn`, `compaction`, `refusal` and `model_context_window_exceeded`.

### `ResponseStatus`

A `str` enum with the values `queued`, `in_progress`, `completed`, `incomplete`, `failed` and `cancelled`.

### `IncompleteReason`

A `str` enum, in `tessaract.types.response`:

| Value | Meaning | OpenAI | Anthropic |
| --- | --- | --- | --- |
| `max_tokens` | Output hit the `max_tokens` limit | `max_output_tokens` | `max_tokens` |
| `context_window` | The conversation filled the model's context window | — | `model_context_window_exceeded` |
| `content_filter` | Output was stopped by a safety filter or refusal | `content_filter` | `refusal` |
| `paused` | The turn isn't finished; send the output back to let the model continue | — | `pause_turn`, `compaction` |

### `ResponseError`

| Field | Type |
| --- | --- |
| `message` | `str` |
| `code` | `str \| None` |

---

## Output items

`tessaract.types.output_types`. Every item has a `type` discriminator, a `raw` field that holds the native provider object, which is used to replay the item in the history, and a `provider` field: the provider that produced it (`"openai"`, `"anthropic"`, `"google"` or `"openrouter"`). `send` sets `provider` on every item of a response, including the `TextOutputItem`s inside an `AssistantMessage`. On an item you build yourself it can be `None`, which is treated as coming from whichever provider you send it to. See [History from another provider](#history-from-another-provider).

| Class | `type` | Fields |
| --- | --- | --- |
| `AssistantMessage` | `"assistant_message"` | `role="assistant"`, `content: list[TextOutputItem]`, `provider`, `raw` |
| `TextOutputItem` | `"text"` | `text: str`, `annotations: list[Annotation]`, `provider`, `raw` |
| `ReasoningOutputItem` | `"reasoning"` | `id`, `text` (the summary), `content` (the raw reasoning), `provider`, `raw` |
| `FunctionCallOutputItem` | `"function_call"` | `call_id`, `name`, `arguments: dict`, `provider`, `raw` |
| `ComputerCallOutputItem` | `"computer_call"` | `call_id`, `actions: list[ComputerAction]` (see [the action table](tool-calling.md#computer-use)), `status`, `safety_checks: list[SafetyCheck]` (`id`, `code`, `message`; OpenAI only), `provider`, `raw` |
| `ShellCallOutputItem` | `"shell_call"` | `call_id`, `executed_by` (`"client"`: answer with a `ShellToolResult`; `"provider"`: it already ran), `commands: list[str]`, `output: list[ShellCommandOutput]` (provider calls), `file_ids` and `error` (Anthropic provider calls), `timeout_ms`, `max_output_length` (OpenAI), `restart` (Anthropic), `status`, `provider`, `raw` |
| `WebSearchCallOutputItem` | `"web_search_call"` | `call_id`, `status` (`"in_progress"`, `"searching"`, `"completed"` or `"failed"`), `action` (`"search"`, `"open_page"` or `"find_in_page"`), `queries: list[str]`, `url`, `pattern`, `sources: list[WebSource]` (`url`, `title`, `page_age`), `error`, `provider`, `raw` |
| `ProviderOutputItem` | `"provider_output"` | `provider_type` (the native item type), `provider`, `raw` |

The OpenAI and OpenRouter adapters return an assistant message as a `ProviderOutputItem` (`provider_type="message"`) when it contains anything other than `output_text`, such as a refusal. Annotations and citations stay on the `AssistantMessage`. It still replays correctly, and you can inspect it through `.raw`.

The Anthropic adapter returns neighbouring text blocks as one `AssistantMessage` whose `raw` is the list of native text blocks. Thinking blocks become `ReasoningOutputItem`s with `id=None`. A web search's `server_tool_use` and `web_search_tool_result` blocks become one `WebSearchCallOutputItem` whose `raw` is the list of both blocks. A code execution `bash_code_execution` call and its result block become one `ShellCallOutputItem` with `executed_by="provider"`. A `tool_use` block with `toolset_name: "computer"` becomes a `ComputerCallOutputItem` with one action, and a `bash` `tool_use` block becomes a `ShellCallOutputItem` when the request has a `ShellTool`. `redacted_thinking`, other server tool blocks and any other block types become `ProviderOutputItem`s. Unknown OpenAI output item types are also returned as `ProviderOutputItem`s. An OpenAI `shell_call` in a container and its `shell_call_output` become one `ShellCallOutputItem` with `executed_by="provider"`, whose `raw` is the list of both items.

`ProviderOutputItem` only holds native types that have no canonical type yet; see [Type names](tool-calling.md#type-names).

`TextOutputItem.annotations` holds citations as `Annotation` objects (`provider`, `provider_type`, `source`, `title`, `cited_text`, `provider_metadata`). On Anthropic they come from a text block's `citations`, and `source` is the URL, source or file ID.

`OutputType` is the union of all of these.

---

## Stream events

`tessaract.types.streaming.event_types`. `StreamEventUnion` is the union of all event classes. Every event has a `raw_event` field.

| Class | `type` |
| --- | --- |
| `ResponseStartedEvent` | `response_started` |
| `ResponseCompletedEvent` | `response.completed` |
| `ResponseFailedEvent` | `response.failed` |
| `TextDeltaEvent` | `text.delta` |
| `ReasoningStartedEvent` | `reasoning.started` |
| `ReasoningSummaryDeltaEvent` | `reasoning_summary.delta` |
| `ReasoningTextDeltaEvent` | `reasoning_text.delta` |
| `FunctionCallArgumentDeltaEvent` | `tool_arguments.delta` |
| `ToolCallStartedEvent` | `tool_call.started` |
| `ServerToolCallStartedEvent` | `server_tool_call.started` |
| `OutputItemCompletedEvent` | `output_item.done` |
| `CustomProviderEvent` | `custom_provider_event` (the native event name is in `provider_type`) |

Field details are in [Streaming](streaming.md#event-reference).
