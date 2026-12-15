import pytest

pytest.importorskip("openrouter")

from tessaract import (
    CacheOptions,
    ComputerToolResult,
    ComputerUseTool,
    FunctionTool,
    FunctionToolResult,
    InputSchema,
    Property,
    ProviderTool,
    ProviderToolResult,
    ReasoningOptions,
    ShellTool,
    ShellToolResult,
    SystemPrompt,
    UnsupportedToolOptionError,
    UserMessage,
)
from tests.fixtures import openrouter as payloads

MODEL = "or/openai/gpt-5-mini"

WEATHER = FunctionTool(
    name="get_weather",
    description="Get the current temperature for a city.",
    input_schema=InputSchema(
        properties={
            "city": Property(type="string", description="City name."),
            "units": Property(type="string", enum=["c", "f"]),
        },
        required=["city", "units"],
    ),
)


@pytest.fixture(autouse=True)
def _serve_a_message(openrouter_api):
    openrouter_api.responses = [payloads.response([payloads.message("ok")])]


def test_model_keeps_the_openrouter_vendor_prefix(openrouter_client, openrouter_api):
    openrouter_client.send(model="or/anthropic/claude-sonnet-5.5", input="hi")

    assert openrouter_api.last_body["model"] == "anthropic/claude-sonnet-5.5"


def test_messages_and_instructions(openrouter_client, openrouter_api):
    openrouter_client.send(
        model=MODEL,
        input=[SystemPrompt(content="Be brief."), "hi", UserMessage(content=[{"type": "input_text", "text": "there"}])],
        instructions="Answer in French.",
        max_tokens=256,
    )

    body = openrouter_api.last_body
    assert body["input"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "user", "content": [{"type": "input_text", "text": "there"}]},
    ]
    assert body["instructions"] == "Answer in French."
    assert body["max_output_tokens"] == 256
    # OpenRouter keeps no state, so the SDK always sends store: false
    assert body["store"] is False


def test_encrypted_reasoning_is_always_requested(openrouter_client, openrouter_api):
    openrouter_client.send(model=MODEL, input="hi", request_options={"include": ["file_search_call.results"]})

    assert openrouter_api.last_body["include"] == ["file_search_call.results", "reasoning.encrypted_content"]


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (ReasoningOptions(effort="low", summary="auto"), {"effort": "low", "summary": "auto"}),
        (ReasoningOptions(effort="extra_high"), {"effort": "xhigh"}),
        (ReasoningOptions(effort="max", mode="pro"), {"effort": "max", "mode": "pro"}),
        (ReasoningOptions(mode="enabled", budget=2048), {"enabled": True, "max_tokens": 2048}),
        (ReasoningOptions(mode="disabled"), {"enabled": False}),
        # native_options add fields; the typed fields win
        (
            ReasoningOptions(effort="high", native_options={"effort": "low", "context": "all_turns"}),
            {"effort": "high", "context": "all_turns"},
        ),
    ],
)
def test_reasoning_options(openrouter_client, openrouter_api, options, expected):
    openrouter_client.send(model=MODEL, input="hi", reasoning=options)

    assert openrouter_api.last_body["reasoning"] == expected


def test_reasoning_is_left_out_when_not_set(openrouter_client, openrouter_api):
    openrouter_client.send(model=MODEL, input="hi")

    assert "reasoning" not in openrouter_api.last_body


@pytest.mark.parametrize(
    ("options", "match"),
    [
        (ReasoningOptions(mode="adaptive"), "mode"),
        (ReasoningOptions(mode="between_tools"), "mode"),
        (ReasoningOptions(summary="omitted"), "summary"),
    ],
)
def test_unsupported_reasoning_options_raise(openrouter_client, options, match):
    with pytest.raises(ValueError, match=match):
        openrouter_client.send(model=MODEL, input="hi", reasoning=options)


def test_function_tools_are_strict_by_default(openrouter_client, openrouter_api):
    openrouter_client.send(model=MODEL, input="hi", tools=[WEATHER])

    assert openrouter_api.last_body["tools"] == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get the current temperature for a city.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name."},
                    "units": {"type": "string", "enum": ["c", "f"]},
                },
                "required": ["city", "units"],
                "additionalProperties": False,
            },
        }
    ]


@pytest.mark.parametrize(
    ("result", "is_error", "expected_output"),
    [
        ("19C", False, "19C"),
        ({"temperature": 19}, False, '{"temperature": 19}'),
        ([{"type": "input_text", "text": "19C"}], False, [{"type": "input_text", "text": "19C"}]),
        ("city not found", True, '{"error": "city not found"}'),
    ],
)
def test_function_tool_results(openrouter_client, openrouter_api, result, is_error, expected_output):
    openrouter_client.send(
        model=MODEL, input=[FunctionToolResult(call_id="call_1", result=result, is_error=is_error)]
    )

    assert openrouter_api.last_body["input"] == [
        {"type": "function_call_output", "call_id": "call_1", "output": expected_output}
    ]


def test_provider_tools_and_results_are_sent_unchanged(openrouter_client, openrouter_api):
    datetime_tool = ProviderTool(provider="openrouter", definition={"type": "openrouter:datetime"})
    result = ProviderToolResult(
        provider="openrouter", item={"type": "function_call_output", "call_id": "call_9", "output": "done"}
    )

    openrouter_client.send(model=MODEL, input=[result], tools=[datetime_tool])

    body = openrouter_api.last_body
    assert body["tools"] == [{"type": "openrouter:datetime"}]
    assert body["input"] == [{"type": "function_call_output", "call_id": "call_9", "output": "done"}]


def test_provider_tools_for_another_provider_raise(openrouter_client):
    tool = ProviderTool(provider="openai", definition={"type": "image_generation"})

    with pytest.raises(ValueError, match="'openai'"):
        openrouter_client.send(model=MODEL, input="hi", tools=[tool])


def test_request_options_are_sent_and_canonical_parameters_win(openrouter_client, openrouter_api):
    openrouter_client.send(
        model=MODEL,
        input="hi",
        max_tokens=100,
        request_options={
            "provider": {"sort": "price"},
            "models": ["anthropic/claude-haiku-4.5"],
            "max_output_tokens": 5,
        },
    )

    body = openrouter_api.last_body
    assert body["provider"] == {"sort": "price"}
    assert body["models"] == ["anthropic/claude-haiku-4.5"]
    assert body["max_output_tokens"] == 100


@pytest.mark.parametrize(
    "tool",
    [ComputerUseTool(display_width=1024, display_height=768), ShellTool()],
    ids=["computer", "local_shell"],
)
def test_client_tools_have_no_openrouter_equivalent(openrouter_client, openrouter_api, tool):
    with pytest.raises(UnsupportedToolOptionError, match="OpenRouter"):
        openrouter_client.send(model=MODEL, input="hi", tools=[tool])

    assert openrouter_api.requests == []


@pytest.mark.parametrize(
    "result",
    [ComputerToolResult(call_id="call_1", screenshot=b"png"), ShellToolResult(call_id="call_1")],
    ids=["computer", "shell"],
)
def test_client_tool_results_have_no_openrouter_equivalent(openrouter_client, openrouter_api, result):
    with pytest.raises(UnsupportedToolOptionError, match="OpenRouter"):
        openrouter_client.send(model=MODEL, input=["hi", result])

    assert openrouter_api.requests == []


BREAKPOINT = {"mode": "explicit"}


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (CacheOptions(), {"cache_control": {"type": "ephemeral"}}),
        (CacheOptions(mode="implicit", retention="long"), {"cache_control": {"type": "ephemeral", "ttl": "1h"}}),
        (CacheOptions(retention="short", key="docs"), {"cache_control": {"type": "ephemeral", "ttl": "5m"}, "prompt_cache_key": "docs"}),
        (CacheOptions(mode="explicit"), {"prompt_cache_options": {"mode": "explicit"}}),
        (CacheOptions(mode="explicit", retention="long"), {"prompt_cache_options": {"mode": "explicit", "ttl": "12h"}}),
        (CacheOptions(mode="explicit", retention="short"), {"prompt_cache_options": {"mode": "explicit"}}),
    ],
    ids=["default", "implicit_long", "short_with_key", "explicit", "explicit_long", "explicit_short"],
)
def test_cache_options(openrouter_client, openrouter_api, options, expected):
    openrouter_client.send(model=MODEL, input="hi", cache=options)

    body = openrouter_api.last_body
    cache_fields = {key: body[key] for key in ("cache_control", "prompt_cache_options", "prompt_cache_key") if key in body}
    assert cache_fields == expected


def test_no_cache_fields_without_cache_options(openrouter_client, openrouter_api):
    openrouter_client.send(model=MODEL, input="hi")

    body = openrouter_api.last_body
    assert not {"cache_control", "prompt_cache_options", "prompt_cache_key"} & set(body)


def test_typed_cache_options_win_over_request_options(openrouter_client, openrouter_api):
    request_options = {
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
        "prompt_cache_options": {"mode": "explicit", "ttl": "12h"},
        "prompt_cache_key": "native",
    }

    openrouter_client.send(model=MODEL, input="hi", cache=CacheOptions(key="typed"), request_options=request_options)
    body = openrouter_api.last_body
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["prompt_cache_key"] == "typed"

    # mode "explicit" turns automatic caching off, and other native prompt_cache_options fields are kept
    openrouter_client.send(model=MODEL, input="hi", cache=CacheOptions(mode="explicit"), request_options=request_options)
    body = openrouter_api.last_body
    assert "cache_control" not in body
    assert body["prompt_cache_options"] == {"mode": "explicit", "ttl": "12h"}
    assert body["prompt_cache_key"] == "native"


def test_native_cache_fields_are_sent_without_cache_options(openrouter_client, openrouter_api):
    openrouter_client.send(
        model=MODEL, input="hi", request_options={"cache_control": {"type": "ephemeral", "ttl": "1h"}}
    )

    assert openrouter_api.last_body["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_cached_messages_get_a_breakpoint_on_the_last_text_part(openrouter_client, openrouter_api):
    openrouter_client.send(
        model=MODEL,
        input=[
            SystemPrompt(content="Be brief.", cache=True),
            UserMessage(
                content=[
                    {"type": "input_image", "image_url": "https://example.com/a.png", "detail": "auto"},
                    {"type": "input_text", "text": "What is this?"},
                ],
                cache=True,
            ),
            UserMessage(content=[{"type": "input_text", "text": "kept", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "12h"}}], cache=True),
            UserMessage(content="not cached"),
        ],
    )

    assert openrouter_api.last_body["input"] == [
        {"role": "system", "content": [{"type": "input_text", "text": "Be brief.", "prompt_cache_breakpoint": BREAKPOINT}]},
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": "https://example.com/a.png", "detail": "auto"},
                {"type": "input_text", "text": "What is this?", "prompt_cache_breakpoint": BREAKPOINT},
            ],
        },
        {"role": "user", "content": [{"type": "input_text", "text": "kept", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "12h"}}]},
        {"role": "user", "content": "not cached"},
    ]


@pytest.mark.parametrize(
    ("result", "is_error", "expected_text"),
    [
        ("19C", False, "19C"),
        ({"temperature": 19}, False, '{"temperature": 19}'),
        ("city not found", True, '{"error": "city not found"}'),
    ],
    ids=["text", "json", "error"],
)
def test_cached_function_tool_results_get_a_breakpoint(openrouter_client, openrouter_api, result, is_error, expected_text):
    openrouter_client.send(
        model=MODEL, input=[FunctionToolResult(call_id="call_1", result=result, is_error=is_error, cache=True)]
    )

    assert openrouter_api.last_body["input"] == [
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [{"type": "input_text", "text": expected_text, "prompt_cache_breakpoint": BREAKPOINT}],
        }
    ]


def test_a_breakpoint_on_content_ending_without_text_raises(openrouter_client, openrouter_api):
    image = {"type": "input_image", "image_url": "https://example.com/a.png", "detail": "auto"}

    with pytest.raises(ValueError, match="input_text"):
        openrouter_client.send(model=MODEL, input=[UserMessage(content=[image], cache=True)])

    assert openrouter_api.requests == []


def test_cached_function_tools_are_sent_without_a_breakpoint(openrouter_client, openrouter_api):
    cached = FunctionTool(name=WEATHER.name, description=WEATHER.description, input_schema=WEATHER.input_schema, cache=True)

    openrouter_client.send(model=MODEL, input="hi", tools=[cached])

    [tool] = openrouter_api.last_body["tools"]
    assert tool["name"] == "get_weather"
    assert not {"cache_control", "prompt_cache_breakpoint"} & set(tool)
