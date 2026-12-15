# Getting started

This guide covers installing Tessaract, configuring the OpenAI, Anthropic, Google Gemini and OpenRouter providers, sending requests, keeping conversation history across turns and across providers, and handling errors.

## Installation

Tessaract requires **Python 3.11+**. Install the extra for each provider you use:

```bash
python -m pip install "tessaract[openai]"             # OpenAI
python -m pip install "tessaract[anthropic]"          # Anthropic
python -m pip install "tessaract[openai,anthropic]"   # both
python -m pip install "tessaract[openrouter]"         # OpenRouter (preview)
python -m pip install "tessaract[google]"             # Google Gemini (preview)
```

If you use uv, add it to your project with `uv add "tessaract[openai,anthropic]"`.

To work from a checkout of this repository, run `uv sync --extra openai --extra anthropic` (the repository requires uv 0.13.5 or later; `uv self update` upgrades it) or `python -m pip install -e ".[openai,anthropic]"` from the repository root.

Each extra installs that vendor's SDK. Tessaract imports an SDK only when you create its provider, so installing the core package alone is possible, but each provider raises an `ImportError` that names its missing extra.

## Configure a provider

Set the API key for each provider you use in your shell:

```bash
export OPENAI_API_KEY="your-openai-key"
export ANTHROPIC_API_KEY="your-anthropic-key"
export GOOGLE_API_KEY="your-gemini-key"          # or GEMINI_API_KEY
export OPENROUTER_API_KEY="your-openrouter-key"
```

```python
import os
from tessaract import OpenAIProvider, Tessaract

client = Tessaract(
    providers={
        "oai": OpenAIProvider(api_key=os.environ["OPENAI_API_KEY"]),
    }
)
```

`Tessaract(providers=...)` takes a dict that maps a **prefix** to a provider. The prefix is your choice. It's what you put before the `/` in a model name:

```python
client.send(model="oai/gpt-5.6-luna", input="Hi")
#                  ^^^ prefix   ^^^^^^^^^^^^^ model sent to OpenAI
```

If the prefix isn't registered, `send()` raises `ValueError`.

### Anthropic

`AnthropicProvider` works the same way. It builds an `anthropic.Anthropic` client from the same typed fields and `provider_args`, and reads `ANTHROPIC_API_KEY` when you don't pass `api_key`:

```python
from tessaract import AnthropicProvider, OpenAIProvider, Tessaract

client = Tessaract(providers={"oai": OpenAIProvider(), "ant": AnthropicProvider()})

client.send(model="ant/claude-opus-5-5", input="Hi")
```

You can register several providers and switch between them by changing only the model prefix. Requests, history, tools and reasoning use the same Tessaract types on all of them.

### Google Gemini (preview)

`GoogleProvider` builds a `google.genai.Client` and reads `GOOGLE_API_KEY`, then `GEMINI_API_KEY`, when you don't pass `api_key`. To use Gemini Enterprise (Vertex AI) with your Google Cloud credentials instead of a key, pass `provider_args={"vertexai": True, "project": "my-project", "location": "global"}`.

```python
from tessaract import GoogleProvider, Tessaract

client = Tessaract(providers={"g": GoogleProvider()})

client.send(model="g/gemini-4-neon", input="Hi")
```

Gemini signs parts of its output with *thought signatures* and needs them back on the next turn. They're kept in each output item's `raw`, so appending `response.output` to the history is all you do. See [`GoogleProvider`](api-reference.md#googleprovider) for how tools, reasoning and caching map to Gemini.

### OpenRouter (preview)

`OpenRouterProvider` reaches hundreds of models, open-weight ones included, through OpenRouter's Responses API. It reads `OPENROUTER_API_KEY`. Keep OpenRouter's own model ID after the prefix: only the first `/` separates the prefix, so `"or/qwen/qwen3-coder-next"` sends `qwen/qwen3-coder-next`.

```python
from tessaract import OpenRouterProvider, Tessaract

client = Tessaract(providers={"or": OpenRouterProvider()})

client.send(model="or/qwen/qwen3-coder-next", input="Hi")
```

Requests time out after 10 minutes unless you pass `timeout=` (in seconds). The OpenRouter SDK retries a failed connection with a backoff that can last up to an hour, so an unreachable network can look like a hang. Pass `provider_args={"retry_config": RetryConfig(...)}` to shorten it, or `max_retries=0` to turn retries off. See [`OpenRouterProvider`](api-reference.md#openrouterprovider).

### Passing options to the SDK client

Every provider takes the same typed client options (`api_key`, `base_url`, `timeout`, `max_retries`, `default_headers`, `default_query`) plus `provider_args` for anything else. `GoogleProvider` and `OpenRouterProvider` translate them to their SDK's arguments; see the [API reference](api-reference.md#providers). `OpenAIProvider` builds an `openai.OpenAI` client. The common client options are fields on the provider, and they're passed to the SDK when they're set:

```python
OpenAIProvider(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url="https://my-proxy.example.com/v1",
    timeout=60,
    max_retries=3,
    default_headers={"X-Team": "agents"},
    default_query={"api-version": "2026-01-01"},
)
```

For any other `openai.OpenAI(...)` argument, such as `organization` or `project`, use `provider_args`. Keys in `provider_args` override the typed fields:

```python
OpenAIProvider(provider_args={"organization": "org_...", "project": "proj_..."})
```

`AnthropicProvider` passes the same fields and `provider_args` to `anthropic.Anthropic(...)`:

```python
AnthropicProvider(
    base_url="https://my-proxy.example.com",
    timeout=120,
    max_retries=3,
    default_headers={"X-Team": "agents"},
)
```

### API key

If you don't pass `api_key`, each provider reads its environment variable: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) and `OPENROUTER_API_KEY`. If it isn't set, the provider raises `ValueError` when you create it, before any request is made:

```python
client = Tessaract(
    providers={
        "oai": OpenAIProvider(),      # uses $OPENAI_API_KEY
        "ant": AnthropicProvider(),   # uses $ANTHROPIC_API_KEY
        "g": GoogleProvider(),        # uses $GOOGLE_API_KEY or $GEMINI_API_KEY
        "or": OpenRouterProvider(),   # uses $OPENROUTER_API_KEY
    }
)
```

A common pattern is a `.env` file with [`python-dotenv`](https://pypi.org/project/python-dotenv/):

```python
from dotenv import load_dotenv
load_dotenv()
```

## Send a request

```python
response = client.send(model="oai/gpt-5.6-luna", input="Write a haiku about tesseracts.")

print(response.output_text)   # concatenated assistant text
print(response.id)            # provider response id
print(response.usage)         # normalized token counts
```

Every response has a canonical `status` (`"completed"`, `"incomplete"`, ...). When the output stopped early, `incomplete_reason` says why, the same way on every provider:

```python
if response.status == "incomplete":
    print(response.incomplete_reason)   # "max_tokens", "context_window", "content_filter" or "paused"
```

Provider-specific fields live on the response subclass. For example, an `AnthropicResponse` also has the native `stop_reason` (`"end_turn"`, `"tool_use"`, `"max_tokens"`, ...). `response.provider` is `"openai"` or `"anthropic"`; use `isinstance` when you need the subclass's fields:

```python
from tessaract.types.response import AnthropicResponse

if isinstance(response, AnthropicResponse):
    print(response.stop_reason)
```

`send()` takes these parameters:

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | `str` | required | `"<prefix>/<model>"` |
| `input` | `str \| list` | required | A prompt string, or the conversation history |
| `stream` | `bool` | `False` | If `True`, returns an iterator of stream events |
| `reasoning` | `ReasoningOptions \| None` | `None` | Reasoning effort and summary settings. See [Reasoning](reasoning.md) |
| `tools` | `list[FunctionTool] \| None` | `None` | Tools the model may call. See [Tool calling](tool-calling.md) |
| `request_options` | `dict \| None` | `None` | Extra native request parameters, passed through to the provider |
| `max_tokens` | `int \| None` | `None` | Maximum output tokens. Sent to OpenAI as `max_output_tokens`, and left out when `None`. Anthropic requires a value, so when it's `None` the Anthropic adapter sends a default of **16,000** (`DEFAULT_ANTHROPIC_MAX_TOKENS`). Setting it explicitly is recommended for Anthropic models, because their output limits differ. |
| `instructions` | `str \| None` | `None` | System instructions for this request. Sent to OpenAI as the native `instructions` parameter, and to Anthropic as the first `system` block. |

### Instructions

`instructions=` is the portable way to give a request system instructions:

```python
client.send(model="ant/claude-opus-5-5", input="Tell me about the sea.", instructions="Answer like a pirate.")
```

On OpenAI it's the native `instructions` parameter, so it applies to this request only and isn't carried forward with `previous_response_id`. `request_options={"instructions": ...}` still works on OpenAI. If you set both, `instructions=` wins. Anthropic has no native `instructions` option, so `request_options={"instructions": ...}` raises a `ValueError` on Anthropic that points to `instructions=`. On Anthropic, `instructions=` isn't stored anywhere, so pass it on every request. On OpenRouter it's the native `instructions` parameter, and on Gemini the first part of `system_instruction`.

You can also put `SystemPrompt` items in `input`. On OpenAI and OpenRouter they're system messages in the conversation; on Anthropic they're moved to the top-level `system` parameter after `instructions`, and on Gemini to `system_instruction`. Set `cache=True` on a `SystemPrompt` to cache the prompt up to the end of it; see [Prompt caching](#prompt-caching).

### `request_options`: native pass-through

Anything in `request_options` is merged into the native call (`responses.create(...)` for OpenAI, `messages.create(...)` for Anthropic). Use it for parameters Tessaract doesn't model yet:

```python
client.send(
    model="oai/gpt-5.6-luna",
    input="Tell me about the sea.",
    request_options={
        "temperature": 0.7,
        "prompt_cache_key": "sea-facts",
    },
)
```

For Anthropic, the same mechanism reaches `messages.create(...)` parameters such as `temperature`, `stop_sequences`, `tool_choice` and `metadata`:

```python
client.send(
    model="ant/claude-opus-5-5",
    input="Tell me about the sea.",
    max_tokens=4096,
    request_options={"stop_sequences": ["\n\n"]},
)
```

Canonical parameters (`model`, `input`, `tools`, `reasoning`, `max_tokens`, `instructions`) always take precedence. If `request_options` contains one of them, the canonical value wins. On Anthropic, `messages`, `system`, `thinking` and `output_config.effort` are canonical too, since the adapter builds them from `input`, `instructions` and `reasoning`. Other `output_config` fields, such as a structured output `format`, are kept. The same rule applies to keys inside `request_options["extra_body"]`.

### Prompt caching

OpenAI and Anthropic cache a prompt prefix up to a *breakpoint*, so a later request that starts with the same bytes reads it from the cache instead of processing it again. Tessaract configures this in two places: `cache=CacheOptions(...)` on `send()` for the request, and `cache=True` on an input item or tool to put a breakpoint at the end of it. Gemini caches prompt prefixes automatically and ignores both; pass an explicit cache as `request_options={"cached_content": name}`. OpenRouter passes both on to the provider it routes to; see [OpenRouter](#openrouter-caching) below.

```python
from tessaract import CacheOptions, SystemPrompt

client.send(
    model=MODEL,  # "oai/gpt-5.6-luna" or "ant/claude-opus-5-5"
    input=[SystemPrompt(content=LONG_DOCS, cache=True), "Summarise section 3."],
    cache=CacheOptions(mode="implicit"),
)
```

#### `CacheOptions`

| Field | OpenAI | Anthropic |
| --- | --- | --- |
| *(no `CacheOptions`)* | Caching stays on: OpenAI caches automatically. On `gpt-5.6`+, that's one automatic breakpoint | No automatic breakpoint; only `cache=True` breakpoints are cached |
| *(any `CacheOptions`)* | Nothing extra | Top-level `cache_control`, which places one automatic breakpoint on the last cacheable block |
| `mode="implicit"` | `prompt_cache_options={"mode": "implicit"}` | Same as passing any `CacheOptions` |
| `mode="explicit"` | `prompt_cache_options={"mode": "explicit"}`: no automatic breakpoint | No top-level `cache_control` |
| `retention="short"` / `"long"` | Ignored | `ttl="5m"` / `"1h"` on the automatic breakpoint and on every breakpoint without its own `ttl` |
| `key` | `prompt_cache_key` | Ignored |

The defaults differ when you pass nothing: OpenAI caches automatically, Anthropic doesn't. Pass `CacheOptions()` to get automatic caching on both.

`"implicit"` suits agents and chats, where each request extends the previous one: the automatic breakpoint follows the end of the conversation, so the whole history is read from the cache on the next turn. `"explicit"` suits requests that share one large prefix and end in one-off content, such as many questions about the same document. There an automatic breakpoint would write the one-off ending to the cache on every request (Anthropic bills cache writes above the normal input price) without it ever being read back. With `"explicit"` and no `cache=True` breakpoints, the request isn't cached at all.

Typed values take precedence over the same keys in `request_options`. On OpenAI, other `prompt_cache_options` fields you pass in `request_options`, such as `ttl`, are kept.

**On OpenAI, `mode` and `cache=True` need `gpt-5.6` or later.** Older OpenAI models only cache automatically, and reject both `prompt_cache_options` and `prompt_cache_breakpoint`. With an older model, leave `mode` and `cache=True` out; automatic caching and `key` still work. `prompt_cache_options` is only sent when `mode` is set, so a plain `CacheOptions()` or `CacheOptions(key=...)` is safe on any model.

OpenAI's cache lifetime controls also depend on the model: `prompt_cache_retention` is deprecated, `gpt-5.5` rejects `"in_memory"`, and `prompt_cache_options.ttl` currently accepts only its default `"30m"`. Since no single value works across models, `retention` is not sent to OpenAI; pass model-specific fields in `request_options`.

On Anthropic, entries with a longer TTL must come before entries with a shorter one. That's why `retention` also applies to breakpoints without their own `ttl`: a 5-minute breakpoint on the system prompt followed by a 1-hour automatic breakpoint would be rejected.

#### Breakpoints: `cache=True`

`cache=True` marks the end of an item as a breakpoint:

```python
from tessaract import FunctionTool, FunctionToolResult, SystemPrompt, UserMessage

SystemPrompt(content=LONG_INSTRUCTIONS, cache=True)
UserMessage(content=LONG_DOCUMENT, cache=True)
FunctionToolResult(call_id=call.call_id, result=output, cache=True)
FunctionTool(name="search", description="...", cache=True)  # Anthropic only
```

| Item | OpenAI (`gpt-5.6`+) | Anthropic |
| --- | --- | --- |
| `SystemPrompt`, `UserMessage` | `prompt_cache_breakpoint` on the last content part; string content becomes one `input_text` part | `cache_control` on the last content block; string content becomes one `text` block |
| `FunctionToolResult` | `prompt_cache_breakpoint` on the last output part; string or JSON output becomes one `input_text` part | `cache_control` on the `tool_result` block |
| `FunctionTool` | Ignored. OpenAI has no breakpoints on tool definitions; tools come before the input, so any later breakpoint covers them | `cache_control` on the tool definition. Put it on the last tool to cache all of them |

A breakpoint that's already in the native content (`cache_control` or `prompt_cache_breakpoint`) is kept as it is. Each provider writes at most four breakpoints per request, and on both the automatic breakpoint counts as one of the four. On OpenAI, breakpoints need `gpt-5.6` or later, as described above.

Prefixes shorter than the provider's minimum aren't cached, and there is no error. Cache reads and writes are reported in `response.usage.cached_input_tokens` and `response.usage.cache_write_input_tokens`.

#### OpenRouter caching

OpenRouter forwards caching to the provider it routes to. Most providers it serves (OpenAI, DeepSeek, Grok, Gemini 2.5+ and others) cache automatically; Anthropic models need `CacheOptions` or a `cache=True` breakpoint to cache anything.

| Option | Sent to OpenRouter as |
| --- | --- |
| *(any `CacheOptions`)* except `mode="explicit"` | Top-level `cache_control`: automatic caching on Anthropic models (and on Vertex, Bedrock and Azure) |
| `mode="explicit"` | No top-level `cache_control`, and `prompt_cache_options={"mode": "explicit"}` for OpenAI `gpt-5.6`+ |
| `retention="short"` / `"long"` | The top-level `cache_control`'s `ttl`, `"5m"` / `"1h"`. With `mode="explicit"`, `"long"` is `prompt_cache_options.ttl="12h"` and `"short"` keeps the default |
| `key` | `prompt_cache_key`, which OpenRouter also uses to keep requests on the same provider |
| `cache=True` on a `SystemPrompt`, `UserMessage` or `FunctionToolResult` | `prompt_cache_breakpoint` on the last `input_text` part; OpenRouter converts it to `cache_control` for Anthropic and Gemini |
| `cache=True` on a tool | Ignored: OpenRouter's Responses API has no breakpoints on tools, and any later breakpoint covers them |

OpenRouter's Responses API only takes a breakpoint on a text part, so `cache=True` on content that ends with an image or a file raises `ValueError`; put it on a later message instead. A breakpoint carries no `ttl` to Anthropic, so a breakpoint written with `retention="long"` and `mode="explicit"` still lives 5 minutes there. Pass a session id in `request_options={"session_id": ...}` to keep a conversation on one provider, so its cache keeps hitting.

#### Native breakpoints

You can still write breakpoints in each provider's own format, for example to give one breakpoint its own Anthropic `ttl`:

```python
SystemPrompt(content=[{"type": "text", "text": LONG_INSTRUCTIONS, "cache_control": {"type": "ephemeral", "ttl": "1h"}}])
FunctionTool(name="search", description="...", provider_options={"cache_control": {"type": "ephemeral"}})
FunctionToolResult(call_id=call.call_id, result=output, provider_options={"cache_control": {"type": "ephemeral"}})
```

## Multi-turn conversations

`input` can be a list that mixes these types:

| Item | Meaning |
| --- | --- |
| `str` | Shorthand for `UserMessage(content=...)` |
| `UserMessage` | A user turn |
| `SystemPrompt` | System instructions |
| `FunctionToolResult` | The result of a function call the model asked for |
| Any item from `response.output` | The model's earlier output, replayed from its native `raw` form |

So to continue a conversation, you append the model's output to your history:

```python
from tessaract import SystemPrompt, UserMessage

history = [SystemPrompt(content="Answer concisely."), UserMessage(content="My name is Ada.")]
response = client.send(model="oai/gpt-5.6-luna", input=history)
history.extend(response.output)

history.append(UserMessage(content="What's my name?"))
response = client.send(model="oai/gpt-5.6-luna", input=history)
print(response.output_text)   # "Your name is Ada."
```

Every output item keeps the provider's native object in `.raw`. When you send it back, Tessaract passes the raw object as-is, so the history stays lossless. For Anthropic and Gemini, the adapter also groups the replayed items into the alternating user and assistant turns the API expects. Reasoning items, message IDs, thought signatures and anything else the provider needs for the next turn are preserved. Each item also records the provider that produced it in `item.provider`, which lets you [switch providers mid-conversation](#switching-providers-mid-conversation).

> Append **all** of `response.output`, not only the text. Reasoning models perform best, and function calling only works, when earlier reasoning items and function calls are sent back with their results.

### A simple chat loop

With `OPENAI_API_KEY` set as above, save this example as `chat.py` and run `python chat.py`. To chat with Claude instead, register `AnthropicProvider()` under `"ant"` and use `model="ant/claude-opus-5-5"`:

```python
from tessaract import OpenAIProvider, Tessaract, UserMessage

client = Tessaract(providers={"oai": OpenAIProvider()})
history = []

print("Chat with Tessaract. Type /exit to quit.")

while True:
    try:
        message = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break

    if message.lower() == "/exit":
        break
    if not message:
        continue

    history.append(UserMessage(content=message))
    response = client.send(model="oai/gpt-6-luna", input=history)
    print(f"Assistant: {response.output_text}")
    history.extend(response.output)
```

The loop sends the full conversation on each turn. It stores every item in `response.output`, so a follow-up question has the context from earlier replies. No tools are involved.

### Saving and resuming a conversation

`dump_history` turns a history into JSON data and `load_history` turns it back, so a conversation can outlive the process:

```python
import json
from tessaract import dump_history, load_history

with open("chat.json", "w") as f:
    json.dump(dump_history(history), f)

# later, or in another process
with open("chat.json") as f:
    history = load_history(json.load(f))
history.append(UserMessage(content="Where were we?"))
response = client.send(model="oai/gpt-6-luna", input=history)
```

The native payloads are saved too, so the loaded history replays exactly like the original. See [Saving history](api-reference.md#saving-history).

### Switching providers mid-conversation

You can send a history to a different provider than the one that produced it. Tessaract converts the other provider's items, and issues a `HistoryConversionWarning` saying what it did:

```python
from tessaract import GoogleProvider, OpenRouterProvider, Tessaract, UserMessage

client = Tessaract(providers={"g": GoogleProvider(), "or": OpenRouterProvider()})

history = [UserMessage(content="Plan a three-day trip to Lisbon.")]
history.extend(client.send(model="g/gemini-4-neon", input=history).output)

history.append(UserMessage(content="Now make it cheaper."))
response = client.send(model="or/qwen/qwen3-coder-next", input=history)
# HistoryConversionWarning: The input has items from google; they were converted for openrouter.
# Sent in a portable form: 1 message. See tessaract.HistoryConversionWarning.
```

Messages, function calls, and the shell and computer use calls your code ran (a local `ShellTool`, a `ComputerUseTool`) are rebuilt in the new provider's format, so a switch works even between a call and its result. A shell or computer call stays one when the new provider has the tool and you pass it in `tools`; otherwise, as on Gemini and OpenRouter, it becomes a call to a function named `shell` or `computer`, screenshots included. Reasoning and server tool items, such as a web search, are left out: they're encrypted or signed for the provider that produced them. Switching back sends the first provider's items natively again.

To refuse the conversion instead, make the warning an error, and the request is never sent:

```python
import warnings
import tessaract

warnings.simplefilter("error", tessaract.HistoryConversionWarning)
```

See [History from another provider](api-reference.md#history-from-another-provider) for what happens to each kind of item.

## Handling errors

A failed request raises a `tessaract.APIError` on every provider, so you don't import each SDK's exceptions. Subclasses name the cause:

```python
from tessaract import APIError, AuthenticationError, RateLimitError

try:
    response = client.send(model="oai/gpt-6-luna", input=history)
except AuthenticationError:
    print("Check your API key.")
except RateLimitError as error:
    print(f"Rate limited; retry in {error.retry_after or 10}s.")
except APIError as error:
    print(f"{error.provider} failed: {error.message}")
```

Each error has the `provider`, the HTTP `status_code`, the provider's own `code`, and `retryable`, which is `True` for timeouts, connection errors, 408, 409, 429 and 5xx. The provider SDK's exception is in `error.raw`. Errors in your own input, such as an unregistered prefix, are still `ValueError` or `TypeError`. See [Errors](api-reference.md#errors) for every type and attribute.

## Inspecting output

`response.output` is a list of typed items. You can branch on `item.type`:

```python
for item in response.output:
    match item.type:
        case "assistant_message":
            print("assistant:", "".join(part.text for part in item.content))
        case "reasoning":
            print("reasoning summary:", item.text)
        case "function_call":
            print("call:", item.name, item.arguments)
        case "provider_output":
            print("native item Tessaract doesn't model:", item.provider_type)
```

The full field list is in the [API reference](api-reference.md#output-items).

## Next steps

- [Build an agent with reasoning and tool calling](building-an-agent.md)
- [Stream responses](streaming.md)
