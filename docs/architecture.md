# Architecture

Tessaract has three layers:

```
 your agent code
      │  canonical types (UserMessage, FunctionTool, ReasoningOptions, …)
      ▼
┌──────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Tessaract   │ ──▶ │     Adapter      │ ──▶ │     Provider     │ ──▶ vendor SDK / API
│  (client.py) │     │ (translation)    │     │ (SDK client)     │
└──────────────┘     └──────────────────┘     └──────────────────┘
      ▲                       │
      │   Response / StreamEventUnion (canonical, with .raw)
      └───────────────────────┘
```

## Providers

A **provider** (`providers/`) holds credentials and the vendor SDK client. `OpenAIProvider` builds `openai.OpenAI(...)` from its typed fields plus `provider_args`, falls back to `OPENAI_API_KEY`, and imports the SDK lazily. `AnthropicProvider` does the same with `anthropic.Anthropic(...)` and `ANTHROPIC_API_KEY`, and `OpenRouterProvider` with `openrouter.OpenRouter(...)` and `OPENROUTER_API_KEY`, and `GoogleProvider` with `google.genai.Client(...)` and `GOOGLE_API_KEY` or `GEMINI_API_KEY`, so Tessaract depends only on `pydantic` unless you install an extra.

## Adapters

An **adapter** (`adapters/`) translates in both directions between canonical types and one vendor's API. The `Adapter` base class defines the translation hooks:

| Method | Direction | Purpose |
| --- | --- | --- |
| `map_input_message(UserMessage \| SystemPrompt)` | canonical → native | User turns and system prompts |
| `map_assistant_message(AssistantMessage)` | canonical → native | Earlier assistant text |
| `map_output_item(OutputItem)` | canonical → native | Replays earlier reasoning, function call and provider items. The default returns `item.raw` |
| `map_tool_result(FunctionToolResult)` | canonical → native | Tool outputs |
| `map_function_schema(list[FunctionTool])` | canonical → native | Tool definitions |
| `map_reasoning_params(ReasoningOptions)` | canonical → native | Reasoning configuration |
| `map_reasoning(...)` | canonical → native | Reserved |
| `map_portable_text(str)` | canonical → native | An assistant turn holding only text, for a message another provider wrote |
| `map_portable_function_call(FunctionCallOutputItem)` | canonical → native | A function call another provider's model made, built from `call_id`, `name` and `arguments` |
| `portable_shell_form(item, tools)` | — | How a client-executed shell call from another provider is sent: `"shell"`, this provider's own client shell call (OpenAI and Anthropic, when `tools` has a local `ShellTool`), or `"function"`, a call to a function named `shell` (the base default) |
| `map_portable_shell_call(item, form)` / `map_portable_shell_result(result, form)` | canonical → native | That shell call, and the `ShellToolResult` answering it, in the chosen form. The base builds the `"function"` form from `map_portable_function_call` and `map_tool_result` |
| `portable_computer_form(item, tools, result)` | — | How a computer use call from another provider is sent: `"computer"`, this provider's own computer call (OpenAI and Anthropic, when `tools` has a `ComputerUseTool` and the actions, and for OpenAI the `ComputerToolResult` answering the call, fit), or `"function"`, a call to a function named `computer` (the base default) |
| `map_portable_computer_call(item, form)` / `map_portable_computer_result(result, call, form)` | canonical → native | That computer call, and the `ComputerToolResult` answering it, in the chosen form. The result gets the call too, since one call can become several native calls (Anthropic). The base builds the `"function"` form from `map_portable_function_call`, `portable_computer_function_result` (which each adapter overrides to carry the screenshot as an image) and `map_tool_result` |
| `map_foreign_item(item, tools, result)` | canonical → native | An output item from another provider: calls the hooks above, returns `None` to leave reasoning and server tool items out, and raises `HistoryConversionError` for a call with no portable form (none today) |
| `map_error(exception)` | native → canonical | The `tessaract.APIError` for an exception the SDK or HTTP client raised, or `None` to let it through. The base handles `httpx` connection errors and timeouts |

`OpenAIAdapter`, `AnthropicAdapter`, `OpenRouterAdapter` and `GoogleAdapter` also implement:

- `_normalize_output_item` / `_normalize_output`, which turn native output items into canonical ones
- `_normalize_stream_event`, which turns native stream events into canonical ones
- `_build_request_kwargs`, which merges the canonical parameters with `provider_options` (canonical wins)
- `generate_sync(request) -> Response`
- `generate_stream(request) -> Iterator[StreamEventUnion]`

`AnthropicAdapter._build_request_kwargs` also reshapes the flat list of mapped items into what the Messages API expects. System items move to the top-level `system` parameter, after `request.instructions`. Neighbouring items with the same role are merged into one turn, so a response's thinking, text and `tool_use` blocks become one assistant turn, and the `tool_result`s that follow become one user turn with the results first. When `max_tokens` isn't set it sends `DEFAULT_ANTHROPIC_MAX_TOKENS` (16,000). Requests that use beta-only thinking features go to `client.beta.messages` with the beta header added.

`OpenRouterAdapter` uses OpenRouter's Responses API through the OpenRouter SDK, independently of `OpenAIAdapter`. OpenRouter stores nothing between requests, so it always asks for `reasoning.encrypted_content` and the history carries the reasoning. The SDK only accepts plain dicts as input, so output items are dumped with `model_dump(by_alias=True)` before they are replayed. Server tools can come back as OpenRouter's own items (`openrouter:web_search`, `openrouter:shell`) or the upstream provider's, and both normalize to the same output items.

`GoogleAdapter` uses Gemini's `generateContent` API through the Google Gen AI SDK. Like the Anthropic adapter it reshapes the mapped items into alternating `user` and `model` contents, moves system items to `system_instruction`, and fills in each `function_response`'s name from its call in the history. Output items keep their native `Part`s in `raw`, so thought signatures replay unchanged. Gemini streams parts in chunks with no start or stop events, so the adapter joins text chunks back into parts and reports an item done when the next part starts a different one.

## The request lifecycle

1. `Tessaract.send()` splits `"oai/gpt-…"` into the prefix and the model name, and looks up the provider and adapter.
2. `_build_request_model` converts each `input` item:
   - `str` → `UserMessage` → `adapter.map_input_message`
   - `InputType` → `item.raw(adapter)`, which calls the matching `map_*` hook
   - an output item whose `provider` is another provider → `adapter.map_foreign_item` (a client-executed shell or computer use call's form is remembered by `call_id`, and the `ShellToolResult` or `ComputerToolResult` answering it goes to `adapter.map_portable_shell_result` or `adapter.map_portable_computer_result`; the client looks up a computer call's result in the input first, since it can decide the form), and the client issues one `HistoryConversionWarning` for the request listing what was converted or left out
   - `AssistantMessage` → `adapter.map_assistant_message`
   - other output items → `adapter.map_output_item`, which replays the stored `.raw` native object
3. A canonical `Request` goes to `adapter.generate_sync`, or to `adapter.generate_stream` when `stream=True`.
4. The adapter calls the SDK, then normalizes the result into a `Response` or a stream of events. The client sets `provider` on every output item, and raises an exception from the SDK as the error `adapter.map_error` returns.

## Design principles

- **Canonical first, native always available.** Every canonical object keeps the native payload (`raw`, `raw_response`, `raw_event`), so nothing is lost and you can always go down to the SDK.
- **Lossless history.** Output items replay from `.raw`, so provider-specific state such as reasoning IDs and encrypted content survives across turns. Each item records the provider that produced it, so a history sent to another provider is converted to a portable form, never sent as a native payload the provider can't read, and the caller is told what changed.
- **One error type.** Every provider's failures are raised as `tessaract.APIError` subclasses, with the SDK's exception kept in `raw`.
- **Unknowns pass through.** Output items that Tessaract can't model become `ProviderOutputItem`, and stream events it can't model become `CustomProviderEvent`. Neither is dropped.
- **Canonical parameters win.** `request_options` and `provider_options` can add native parameters, but they can't override the canonical ones.

## Adding a provider

1. Subclass `Provider` and create the SDK client in `__post_init__` from `self._client_kwargs()`. Import the SDK lazily and raise a helpful `ImportError`.
2. Subclass `Adapter`, set `provider_name`, and implement the `map_*` hooks (including `map_portable_text`, `map_portable_function_call` and `map_error`), output normalization, stream normalization, `generate_sync` and `generate_stream`. Add the name to the `provider` literals in `output_types.py`.
3. Register the pair in `Tessaract.register_adapter()`.
4. Add an optional dependency group to `pyproject.toml`.
5. Export the provider from `tessaract/__init__.py`.
