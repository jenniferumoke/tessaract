# Tessaract

A provider-agnostic SDK for building AI agents natively.

Tessaract exists to make it straightforward to build agents that work across multiple providers. It is an unopinionated portal to multi-model intelligence giving you model diversity and full control over how you compose models in your applications. 

Today, Tessaract supports OpenAI's Responses API, Anthropic's Messages API, Google Gemini (preview) and OpenRouter (preview), including streaming, reasoning, and tool calling.

More concretely, Tessaract exposes a **canonical model of the LLM ecosystem**: requests, responses, content, streaming events, tools, usage, errors and reasoning. You write an agent loop once against Tessaract's types, and a provider **adapter** translates to and from each vendor's native API.


> **Status:** OpenAI and Anthropic are supported today, and Google Gemini and OpenRouter are in preview. The same agent code runs on all of them; switch providers by changing the model prefix, even in the middle of a conversation.

---

## Contents

- [Features](#features)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Build an agent with reasoning and tool calling](#build-an-agent-with-reasoning-and-tool-calling)
- [Streaming](#streaming)
- [Errors](#errors)
- [Saving and switching providers](#saving-and-switching-providers)
- [Documentation](#documentation)
- [Project layout](#project-layout)
- [Status and roadmap](#status-and-roadmap)

---

## Features

- **Provider prefixes.** Register a provider under a prefix and address models as `"<prefix>/<model>"`, e.g. `"oai/gpt-5.6-luna"`.
- **Canonical tools.** Define function tools once with `FunctionTool` / `InputSchema` / `Property`, including nested objects, arrays, enums and nullable fields. The adapter emits the provider's native schema.
- **Computer use and shell.** `ComputerUseTool` returns canonical actions (`click`, `type`, `scroll`, …) for your code to run on both providers; answer with `ComputerToolResult`. `ShellTool` supports local execution or provider-managed containers.
- **Server tools.** `WebSearchTool` and hosted `ShellTool` run on the provider's servers and return results directly. Searches come back as typed `WebSearchCallOutputItem`s with their queries and sources. Other native tools work through `ProviderTool`.
- **Canonical reasoning.** Control effort and summaries with `ReasoningOptions`; read reasoning back as `ReasoningOutputItem`s.
- **Typed output.** Responses contain `AssistantMessage`, `ReasoningOutputItem`, `FunctionCallOutputItem` and `ProviderOutputItem` objects. Function-call arguments are already parsed into a `dict`.
- **Canonical streaming events.** Text, reasoning and tool-argument deltas are normalized into typed events (`text.delta`, `reasoning_summary.delta`, `response.completed`, …).
- **Lossless multi-turn history.** Every output item keeps its provider-native `raw` payload, so you can append a response's output straight back into the conversation history. Save a history to JSON with `dump_history` and resume it with `load_history`.
- **Portable history.** Every output item records the provider that produced it. Send a history to another provider and its messages, function calls, local shell calls and computer use calls are converted, with a `HistoryConversionWarning` saying what changed.
- **One error type.** A failed request raises a `tessaract.APIError` subclass (`AuthenticationError`, `RateLimitError`, `APIConnectionError`, …) on every provider, with `retryable` and `retry_after`.
- **Escape hatches everywhere.** `request_options` passes any native request parameter through, `FunctionTool.provider_options` adds native tool fields, and `raw_response` / `raw_event` expose the original SDK objects.

---

## Installation

Tessaract requires **Python 3.11+**. Install the extra for each provider you use: `openai`, `anthropic`, `google` or `openrouter`.

With pip:

```bash
python -m pip install "tessaract[openai]"             # OpenAI
python -m pip install "tessaract[anthropic]"          # Anthropic
python -m pip install "tessaract[google]"             # Google Gemini (preview)
python -m pip install "tessaract[openrouter]"         # OpenRouter (preview)
python -m pip install "tessaract[openai,anthropic]"   # several
```

With uv:

```bash
uv add "tessaract[openai,anthropic]"
```

---

## Quickstart

Set the API key for each provider you use:

```bash
export OPENAI_API_KEY="your-openai-key"
export ANTHROPIC_API_KEY="your-anthropic-key"
export GOOGLE_API_KEY="your-gemini-key"          # or GEMINI_API_KEY
export OPENROUTER_API_KEY="your-openrouter-key"
```

Then send your first request:

```python
from tessaract import AnthropicProvider, OpenAIProvider, Tessaract

client = Tessaract(providers={"oai": OpenAIProvider(), "ant": AnthropicProvider()})

response = client.send(model="oai/gpt-6-luna", input="Say hello in five words.")
print(response.output_text)

response = client.send(model="ant/claude-opus-5-5", input="Say hello in five words.")
print(response.output_text)
```

Each provider reads its key from the environment. Register only the providers you need; `GoogleProvider()` and `OpenRouterProvider()` are registered the same way, e.g. `"g/gemini-4-neon"` or `"or/qwen/qwen3-coder-next"`. The prefixes are your choice; Tessaract sends the model name after `/` to the provider registered under that prefix. For multi-turn conversations, try the [simple chat loop](https://tessaractai.com/getting-started/#a-simple-chat-loop).

---

## Build an agent with reasoning and tool calling

An agent is a loop:

1. Send the conversation history, plus the tools the model may use.
2. Append the model's output (reasoning, messages and function calls) to the history.
3. If the model asked for function calls, run them and append a `FunctionToolResult` for each one.
4. Repeat until the model replies without calling a tool.

```python
import json
import os
from datetime import datetime, timezone

from tessaract import (
    FunctionTool,
    FunctionToolResult,
    InputSchema,
    OpenAIProvider,
    Property,
    ReasoningOptions,
    Tessaract,
    UserMessage,
)

# 1. Plain Python functions the agent can call
def get_time() -> str:
    return datetime.now(timezone.utc).isoformat()

def get_weather(city: str) -> str:
    temps = {"paris": "19C", "amsterdam": "20C"}
    return json.dumps({"temperature": temps.get(city.lower(), "unknown")})

FUNCTIONS = {"get_time": get_time, "get_weather": get_weather}

# 2. Describe them to the model
tools = [
    FunctionTool(
        name="get_time",
        description="Get the current UTC time as an ISO-8601 string.",
        strict=False,
    ),
    FunctionTool(
        name="get_weather",
        description="Get the current temperature for a city.",
        input_schema=InputSchema(
            properties={
                "city": Property(type="string", description="City name, e.g. Paris."),
            },
            required=["city"],
            additionalProperties=False,
        ),
    ),
]

client = Tessaract(
    providers={"oai": OpenAIProvider(api_key=os.environ["OPENAI_API_KEY"])}
)

# 3. The agent loop
def run_agent(history: list, user_text: str) -> str:
    history.append(UserMessage(content=user_text))

    while True:
        response = client.send(
            model="oai/gpt-5.6-luna",
            input=history,
            tools=tools,
            reasoning=ReasoningOptions(effort="medium", summary="auto"),
            instructions="You are a concise, helpful assistant.",
        )

        # Keep reasoning, messages and calls in the history for the next turn
        history.extend(response.output)

        for item in response.output:
            if item.type == "reasoning" and item.text:
                print(f"[thinking] {item.text}")

        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            return response.output_text

        for call in calls:
            result = FUNCTIONS[call.name](**call.arguments)  # arguments is already a dict
            history.append(FunctionToolResult(call_id=call.call_id, result=result))


history: list = []
print(run_agent(history, "What's the weather in Paris, and what time is it?"))
```

To run the same agent on another provider, register it and change `model`, e.g. to `"ant/claude-opus-5-5"`, `"g/gemini-4-neon"` or `"or/qwen/qwen3-coder-next"`. Nothing else in the loop changes. Anthropic requires `max_tokens`; Tessaract sends 16,000 when you don't set it, but passing `max_tokens=` explicitly is recommended.

The step-by-step walkthrough is in the [building an agent guide](https://tessaractai.com/building-an-agent/), with runnable versions in [`examples/`](https://github.com/jenniferumoke/tessaract/tree/main/examples).

### Local or hosted shell

Choose where shell commands run, and add the tool to your request's `tools` list:

```python
from tessaract import ContainerEnvironment, ShellTool

local_shell = ShellTool()  # your application runs the commands
hosted_shell = ShellTool(environment=ContainerEnvironment())  # the provider runs the commands
```

Local execution maps to OpenAI's local shell or Anthropic's bash; hosted execution maps to OpenAI's hosted shell or Anthropic's code execution.

Each `shell_call` identifies who runs it in `executed_by`. For `"client"`, run the commands and append a `ShellToolResult` with the matching `call_id`. For `"provider"`, completed calls include their results in `call.output`; do not submit a `ShellToolResult`. In both modes, append all of `response.output` to the history.

See the [provider-tools guide](docs/provider-tools.md) for result handling and complete agent examples.

---

## Streaming

Pass `stream=True` to get an iterator of canonical events. The final event is `response.completed`, which carries the same `Response` object that a non-streaming call returns, so the agent loop doesn't change:

```python
completed = None

for event in client.send(
    model="oai/gpt-5.6-luna",
    input=history,
    tools=tools,
    stream=True,
    reasoning=ReasoningOptions(effort="medium", summary="auto"),
):
    if event.type == "reasoning.started":
        print("\n[thinking] ", end="")
    elif event.type == "reasoning_summary.delta":
        print(event.delta, end="", flush=True)
    elif event.type == "text.delta":
        print(event.delta, end="", flush=True)
    elif event.type == "response.completed":
        completed = event.response

history.extend(completed.output)
```

See the [streaming guide](https://tessaractai.com/streaming/) for the full event list.

---

## Errors

A failed request raises the same errors on every provider, so an agent that uses several providers catches them once:

```python
from tessaract import APIError, AuthenticationError, RateLimitError

try:
    response = client.send(model="g/gemini-4-neon", input=history)
except AuthenticationError:
    raise SystemExit("Check your API key.")
except RateLimitError as error:
    print(f"Rate limited; retry in {error.retry_after or 10}s.")
except APIError as error:
    print(error.provider, error.status_code, error.code, error.message, error.retryable)
```

The provider SDK's exception is in `error.raw`. See [Errors](https://tessaractai.com/api-reference/#errors).

---

## Saving and switching providers

Save a conversation and resume it later, even between a function call and its result:

```python
import json
from tessaract import dump_history, load_history

with open("chat.json", "w") as f:
    json.dump(dump_history(history), f)

with open("chat.json") as f:
    history = load_history(json.load(f))
```

A history can also move to another provider. Start on Gemini and continue with an open model on OpenRouter:

```python
history.extend(client.send(model="g/gemini-4-neon", input=history, tools=tools).output)
response = client.send(model="or/qwen/qwen3-coder-next", input=history, tools=tools)
# HistoryConversionWarning: The input has items from google; they were converted for openrouter. ...
```

Messages, function calls, and the shell and computer use calls your code ran (a local `ShellTool`, a `ComputerUseTool`) are converted to the new provider's format, results included: a shell or computer call becomes the new provider's own call when it has one and the request offers the matching tool, and a call to a function named `shell` or `computer` otherwise, as on Gemini and OpenRouter. A computer call's screenshot goes with it. Reasoning and server tool items, including shell commands a provider ran in its container, stay behind, since only the provider that produced them can read them. To refuse the conversion instead, use `warnings.simplefilter("error", tessaract.HistoryConversionWarning)`. See [History from another provider](https://tessaractai.com/api-reference/#history-from-another-provider).

---

## Documentation

The documentation site is [tessaractai.com](https://tessaractai.com/).

| Guide | What it covers |
| --- | --- |
| [Getting started](https://tessaractai.com/getting-started/) | Installing, configuring providers, sending your first request, and building multi-turn history |
| [Building an agent](https://tessaractai.com/building-an-agent/) | A step-by-step tutorial for an agent with reasoning and tool calling, both synchronous and streaming |
| [Tool calling](https://tessaractai.com/tool-calling/) | `FunctionTool`, `InputSchema`, `Property`, strict mode, tool results, `provider_options`, server tools (web search and hosted shell), and client-executed computer use and shell |
| [Provider tools](docs/provider-tools.md) | Local and hosted shell execution, web search, computer use, result handling, and complete agent examples |
| [Reasoning](https://tessaractai.com/reasoning/) | `ReasoningOptions`, effort levels, summaries, and reading and preserving reasoning items |
| [Streaming](https://tessaractai.com/streaming/) | Every canonical stream event, and how to build a streaming agent loop |
| [API reference](https://tessaractai.com/api-reference/) | Every public class, field and method |
| [Architecture](https://tessaractai.com/architecture/) | Canonical types, adapters and providers, and how to add a new provider |

Changes between releases, including native items that gained canonical types, are listed in [CHANGELOG.md](CHANGELOG.md).

---

## Project layout

```
src/tessaract/
├── client.py                    # Tessaract client: routes requests to adapters
├── providers/
│   ├── provider.py              # Provider base dataclass
│   ├── openai_provider.py       # OpenAIProvider (wraps openai.OpenAI)
│   ├── anthropic_provider.py    # AnthropicProvider (wraps anthropic.Anthropic)
│   ├── google_provider.py       # GoogleProvider (wraps google.genai.Client)
│   └── openrouter_provider.py   # OpenRouterProvider (wraps openrouter.OpenRouter)
├── adapters/
│   ├── adapter.py               # Adapter base class + protocols, error and history conversion hooks
│   ├── openai/openai_adapter.py # Canonical <-> OpenAI Responses API translation
│   ├── anthropic/anthropic_adapter.py # Canonical <-> Anthropic Messages API translation
│   ├── google/google_adapter.py # Canonical <-> Gemini generateContent translation
│   └── openrouter/openrouter_adapter.py # Canonical <-> OpenRouter Responses API translation
├── errors.py                    # TessaractError, APIError and its subclasses, HistoryConversionWarning
├── history.py                   # dump_history, load_history
├── tools/                       # FunctionTool, WebSearchTool, ComputerUseTool, ShellTool, ProviderTool
└── types/
    ├── input_types.py           # UserMessage, FunctionToolResult
    ├── output_types.py          # AssistantMessage, ReasoningOutputItem, FunctionCallOutputItem, ...
    ├── request.py               # Request, ReasoningOptions
    ├── response.py              # Response, ResponseStatus, ResponseError
    └── streaming/event_types.py # Canonical stream events
```

---

## Status and roadmap

**Working today (OpenAI):**

- Synchronous and streaming requests via the Responses API
- Multi-turn conversations
- Function tools with parallel calls
- Web search via `WebSearchTool`, and any native tool via `ProviderTool`
- Computer use (`computer`) via `ComputerUseTool`, and a local or hosted (container) shell via `ShellTool`
- Reasoning effort and summaries
- Pass-through request options
- Prompt caching via `CacheOptions` (mode and key) and `cache=True` breakpoints
- Token usage on `Response`, including OpenAI usage details

**Working today (Anthropic):**

- Synchronous and streaming requests via the Messages API
- Multi-turn conversations, with automatic grouping into user/assistant turns
- Function tools with parallel calls, and native tool-result error flags
- Web search via `WebSearchTool`, and any native server tool (e.g. web fetch, code execution) via `ProviderTool`
- Computer use (`computer_toolset_20260801`) via `ComputerUseTool`, and bash via `ShellTool`, locally or in Anthropic's container (code execution)
- Adaptive, budgeted and between-tools thinking, effort, and thinking display (including beta `updates`)
- System prompts via `instructions=` or `SystemPrompt`, and prompt caching via `CacheOptions`, `cache=True` breakpoints or `cache_control` pass-through
- Token usage on `Response`, normalized so `input_tokens` includes cached tokens

**Working today (Google Gemini, preview):**

- Synchronous and streaming requests via `generateContent`, on the Gemini Developer API and Gemini Enterprise
- Function tools with parallel calls; thought signatures replayed automatically
- Web search via Grounding with Google Search, and code execution via `ProviderTool`
- Thinking level or budget, and thought summaries

**Working today (OpenRouter, preview):**

- Synchronous and streaming requests via OpenRouter's Responses API, for any model OpenRouter serves
- Function tools, web search and a hosted shell
- Reasoning options, and the request `cost`
- Prompt caching via `CacheOptions` and `cache=True` breakpoints

**Working today (every provider):**

- Canonical errors: `tessaract.APIError` and its subclasses
- Saving and loading a history (`dump_history`, `load_history`)
- Sending a history to another provider, with a `HistoryConversionWarning`

**Planned:**

- Finish details on `Response`
- TestProvider for CI and testing without making live API calls
- built-in utils: agent loop helper, tool schema autowriter
- Token counting
