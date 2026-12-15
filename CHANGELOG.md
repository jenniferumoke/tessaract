# Changelog

## 0.3.2 - 2026-12-15

### Added

- `tessaract.__version__`, the installed package's version.

## 0.3.1 - 2026-12-15

Prompt caching on OpenRouter.

### Added

- Prompt caching on OpenRouter, which used to raise `NotImplementedError`:
  - `CacheOptions` is sent as a top-level `cache_control`, which turns on automatic caching on Anthropic models (and on Vertex, Bedrock and Azure), with `retention` as its `"5m"` / `"1h"` `ttl`. `mode="explicit"` leaves it out and sends `prompt_cache_options={"mode": "explicit"}` (OpenAI `gpt-5.6`+, with `retention="long"` as its `"12h"` `ttl`). `key` is sent as `prompt_cache_key`. Typed values win over the same keys in `request_options`.
  - `cache=True` on a `SystemPrompt`, `UserMessage` or `FunctionToolResult` puts a `prompt_cache_breakpoint` on its last `input_text` part, which OpenRouter converts to `cache_control` for Anthropic and Gemini models. Content that ends in an image or a file raises `ValueError`, since OpenRouter's Responses API only takes a breakpoint on text.
  - `cache=True` on a `FunctionTool`, `WebSearchTool` or `ShellTool` is ignored, as on OpenAI: Responses tool definitions take no breakpoint, and any later breakpoint covers them.

## 0.3.0 - 2026-12-15

Google Gemini and OpenRouter providers (both in preview), one set of error types across providers, and conversation histories you can save, load and move between providers mid-conversation. Provider errors are now raised as Tessaract errors, which breaks code that catches the provider SDKs' exceptions; see below.

### Changed: provider errors are raised as Tessaract errors

A failed provider request used to raise the provider SDK's exception (`openai.APIError`, `anthropic.APIError`, `google.genai.errors.APIError`, `openrouter.errors.OpenRouterError`, or an `httpx` error). It now raises a `tessaract.APIError` subclass on every provider: `AuthenticationError`, `RateLimitError`, `NotFoundError`, `APIConnectionError`, `APITimeoutError` and so on, with `provider`, `status_code`, `code`, `request_id`, `retry_after` and `retryable`. The SDK's exception is in `raw` and is the `__cause__`. Code that caught SDK exceptions must catch the Tessaract ones instead. Gemini's 400 for an invalid or expired API key is an `AuthenticationError`.

### Added

- `GoogleProvider` and `GoogleAdapter`, built on the Google Gen AI SDK (`tessaract[google]`), for the Gemini Developer API and Gemini Enterprise, with `GoogleResponse`. It covers streaming and non-streaming responses, function tools, reasoning (thought summaries, `thinking_level` and `thinking_budget`) and `ProviderTool`s, and replays Gemini's thought signatures across turns. `WebSearchTool` maps to Grounding with Google Search, with sources and citations. `ComputerUseTool` and `ShellTool` raise `UnsupportedToolOptionError`; Gemini code execution is a `ProviderTool`. `examples/gemini_agent.py` runs Gemini agents as a self-check.
- `dump_history` and `load_history` save a conversation history as JSON data and load it back, native payloads included, so a loaded history replays losslessly, including between a function call and its result. The Google adapter replays loaded Gemini parts with their thought signatures.
- A history can be sent to a different provider than the one that produced it. Every output item now records its `provider` (`AssistantMessage`, `TextOutputItem`, `ReasoningOutputItem`, `FunctionCallOutputItem` and `ProviderOutputItem` gained an optional `provider` field, which `send` sets), and items from another provider are converted: messages and function calls are rebuilt from their canonical fields (on Gemini with Google's placeholder thought signature), and reasoning and server tool items are left out. Each conversion issues a `HistoryConversionWarning` listing what was converted and left out; make it an error with `warnings.simplefilter("error", HistoryConversionWarning)` to refuse the conversion. Client-executed shell and computer use calls are converted too, as below. Previously, such a history failed with the target provider's validation error, or an SDK `ValidationError` on OpenRouter. Items with no `provider`, including histories saved before this change, replay natively as before.
- Shell calls your code ran (a local `ShellTool`) are portable too: a history with them can continue on OpenAI, Anthropic, Gemini or OpenRouter. The call keeps its `call_id`, and the `ShellToolResult` that answers it is sent in the same form. On OpenAI and Anthropic, when the request has a local `ShellTool`, the call becomes that provider's own shell call (a `shell_call`, or a `bash` `tool_use` with several commands on separate lines). Otherwise, and always on Gemini and OpenRouter, which have no client shell, it becomes a call to a function named `shell` with `{"commands": [...]}`, and its result one `{"stdout", "stderr", "exit_code"}` object per command. `HistoryConversionWarning` counts them as `shell_call`. Shell calls a provider ran in its container are still left out. `Adapter` gained `portable_shell_form`, `map_portable_shell_call` and `map_portable_shell_result`, and `map_foreign_item` takes the request's `tools`.
- Computer use calls are portable as well: a computer use agent can switch between OpenAI, Anthropic, Gemini and OpenRouter mid-conversation. Previously a `ComputerCallOutputItem` from another provider raised `HistoryConversionError`. The call keeps its `call_id`, and its `ComputerToolResult` is sent in the same form. When the request has a `ComputerUseTool` and the target can express every action, the call becomes that provider's own computer call: on Anthropic, an OpenAI batch of actions is split into one toolset `tool_use` per action (ids `<call_id>_0`, `<call_id>_1`, …; every block but the last is answered `"OK"`, and the last gets the screenshot); on OpenAI, an Anthropic action becomes a `computer_call`, but only when its result is a screenshot alone, since `computer_call_output` carries nothing else. Otherwise, and always on Gemini and OpenRouter, it becomes a call to a function named `computer` with `{"actions": [...]}`, the canonical actions as JSON, and its result holds the output text (`"OK"` when empty) and the screenshot as an image on every provider. Scrolls are converted between Anthropic's wheel clicks and OpenAI's pixels at 100 pixels a click; coordinates aren't scaled. OpenAI safety checks and the result's `provider_options` are left out. `HistoryConversionWarning` counts them as `computer_call`. `Adapter` gained `portable_computer_form`, `map_portable_computer_call`, `map_portable_computer_result` and `portable_computer_function_result`, and `map_foreign_item` takes the `ComputerToolResult` that answers a computer call. `HistoryConversionError` is kept, but no call type Tessaract has today raises it.
- `TessaractError`, the base class of every Tessaract error. `UnsupportedToolOptionError` is now one too, and is still a `ValueError`.
- `"google"` is accepted as the provider of `ProviderTool`, `ProviderToolResult`, `Annotation` and the output items.
- `OpenRouterProvider` and `OpenRouterAdapter`, built on the OpenRouter Python SDK (`tessaract[openrouter]`), with `OpenRouterResponse` and its `cost`. It covers streaming and non-streaming responses, function tools, `ProviderTool`s and reasoning, including encrypted reasoning that replays across turns. `WebSearchTool` and a `ShellTool` with a `ContainerEnvironment` map to OpenRouter's server tools. `ComputerUseTool` and a local `ShellTool` raise `UnsupportedToolOptionError`, since OpenRouter has no native equivalent. Prompt caching comes later.
- `"openrouter"` is accepted as the provider of `ProviderTool`, `ProviderToolResult` and `Annotation`.

### Fixed

- Non-streamed OpenRouter requests that took more than 5 seconds timed out and were retried from scratch, so a response that needed reasoning or a server tool took minutes or never arrived. The OpenRouter SDK uses httpx's 5-second default; `OpenRouterProvider` now sends a 10-minute timeout, like the OpenAI and Anthropic SDKs, when you don't set one.
- `import tessaract` failed with `ModuleNotFoundError: No module named 'openai'` when the `openai` extra wasn't installed, so `tessaract[anthropic]` on its own didn't work.
- OpenAI streaming: a response cut short, e.g. by `max_tokens`, ended with a `custom_provider_event` (`response.incomplete`) and no terminal event. It now ends with `response.completed`, whose `response` has `status` and `incomplete_reason` set, like a non-streaming call. Code that looked for that `custom_provider_event` must check the response instead.

## 0.2.3 - 2026-10-23

### Changed: native items that now have canonical types

These items used to come back as `ProviderOutputItem`. They now come back as canonical types, so code that matched them inside `ProviderOutputItem` (`item.type == "provider_output" and item.provider_type == ...`) must match the new `type` instead. Replaying output into the history is unchanged.

| Native item | Before | Now |
| --- | --- | --- |
| OpenAI `web_search_call` | `ProviderOutputItem` | `WebSearchCallOutputItem` (`"web_search_call"`) |
| Anthropic `server_tool_use` (`web_search`) + `web_search_tool_result` | two `ProviderOutputItem`s | one `WebSearchCallOutputItem` |
| Anthropic `server_tool_use` (`bash_code_execution`) + `bash_code_execution_tool_result` | two `ProviderOutputItem`s | one `ShellCallOutputItem` (`executed_by="provider"`, with `output`) |
| OpenAI `computer_call` | `ProviderOutputItem` | `ComputerCallOutputItem` (`"computer_call"`) |
| OpenAI `shell_call` (local environment) | `ProviderOutputItem` | `ShellCallOutputItem` (`"shell_call"`, `executed_by="client"`) |
| OpenAI `shell_call` (container) + `shell_call_output` | two `ProviderOutputItem`s | one `ShellCallOutputItem` (`executed_by="provider"`, with `output`) |
| Anthropic `tool_use` with `toolset_name: "computer"` | `FunctionCallOutputItem` | `ComputerCallOutputItem` |
| Anthropic `bash` `tool_use`, when the request has a `ShellTool` | `FunctionCallOutputItem` | `ShellCallOutputItem` |

Stream events changed the same way:

- OpenAI `response.output_item.added` for `computer_call` and local `shell_call` items is now `tool_call.started` (was `custom_provider_event`), and for `web_search_call`, `file_search_call`, `code_interpreter_call`, `image_generation_call` and container `shell_call` items it is `server_tool_call.started`.
- An OpenAI container `shell_call` no longer has its own `output_item.done`; the call's `output_item.done` arrives with its `shell_call_output`.
- Anthropic `content_block_start` for `server_tool_use` is now `server_tool_call.started` (`name="shell"` for `bash_code_execution`), and that block's `input_json_delta` events stay `custom_provider_event`s instead of `tool_arguments.delta`.
- A web search's or code execution bash command's `server_tool_use` block no longer has its own `output_item.done`; the call's `output_item.done` arrives with its result block.

### Added

- `WebSearchTool` and `UserLocation`: web search on both providers, returned as `WebSearchCallOutputItem`s.
- `ComputerUseTool` and `ComputerToolResult`: computer use on both providers, with one canonical action set in `tessaract.types.computer_actions`.
- `ShellTool`, `ShellToolResult` and `ShellCommandOutput`: a shell your code runs, on both providers.
- `ContainerEnvironment`: `ShellTool(environment=ContainerEnvironment(...))` runs commands in a provider-managed container: OpenAI's hosted shell, or Anthropic's code execution tool. These calls come back with `executed_by="provider"` and their `output`, and `Response.container_id` names the container to reuse.
- `ProviderTool` and `ProviderToolResult`: any native tool definition and native result, sent unchanged.
- `UnsupportedToolOptionError`, raised when a canonical tool option has no equivalent on the target provider.
- `Usage.server_tool_requests`, server tool calls by tool name.
- `ToolCallStartedEvent.call_type`: `"function_call"`, `"computer_call"` or `"shell_call"`.
- `ServerToolCallStartedEvent` (`server_tool_call.started`).
- `send(tools=...)` accepts any sequence of tools, so a `list[FunctionTool]` still type-checks.

### Fixed

- OpenAI: native tools in `request_options={"tools": [...]}` were overwritten by an empty `tools` list when `tools=` wasn't set.
- Anthropic streaming: `input_json_delta` events of server tool calls were reported as `tool_arguments.delta`.
