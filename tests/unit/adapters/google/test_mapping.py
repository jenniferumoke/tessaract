import pytest

pytest.importorskip("google.genai")

from google.genai import types

from tessaract import (
    ComputerUseTool,
    FunctionTool,
    InputSchema,
    Property,
    ProviderTool,
    ReasoningOptions,
    ShellTool,
    SystemPrompt,
    UnsupportedToolOptionError,
    UserLocation,
    WebSearchTool,
)
from tessaract.types.request import Request
from tests.fixtures import google as payloads

MODEL = f"g/{payloads.MODEL}"


def test_string_input_is_a_user_turn(google_client, google_api):
    google_client.send(model=MODEL, input="hi")

    [request] = google_api.requests
    assert request.method == "POST"
    assert request.url.path.endswith(f"/models/{payloads.MODEL}:generateContent")
    assert google_api.last_body["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]


def test_instructions_precede_system_prompts_and_max_tokens_is_sent(google_client, google_api):
    google_client.send(
        model=MODEL,
        input=[SystemPrompt(content="Be brief."), "hi", SystemPrompt(content=[{"type": "text", "text": "Use metric units."}])],
        instructions="Answer in French.",
        max_tokens=256,
    )

    body = google_api.last_body
    assert body["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    assert body["systemInstruction"]["parts"] == [
        {"text": "Answer in French."}, {"text": "Be brief."}, {"text": "Use metric units."},
    ]
    assert body["generationConfig"]["maxOutputTokens"] == 256


def test_function_declarations_share_one_tool_and_keep_json_schema(google_client, google_api):
    weather = FunctionTool(
        name="get_weather",
        description="Get the weather.",
        strict=True,
        input_schema=InputSchema(
            properties={"city": Property(type="string")}, required=["city"], additionalProperties=False,
        ),
    )
    note = FunctionTool(
        name="save_note",
        description="Save a note.",
        strict=False,
        input_schema=InputSchema(properties={"text": Property(type="string")}),
    )
    time = FunctionTool(name="get_time", description="Get the time.")

    google_client.send(model=MODEL, input="hi", tools=[weather, WebSearchTool(), note, time])

    declarations = [tool["functionDeclarations"] for tool in google_api.last_body["tools"] if "functionDeclarations" in tool]
    # The SDK serializes this nested field as parameters_json_schema inside functionDeclarations.
    assert declarations == [[
        {
            "name": "get_weather", "description": "Get the weather.",
            "parameters_json_schema": {
                "type": "object", "properties": {"city": {"type": "string"}},
                "required": ["city"], "additionalProperties": False,
            },
        },
        {
            "name": "save_note", "description": "Save a note.",
            "parameters_json_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
        },
        {"name": "get_time", "description": "Get the time."},
    ]]


def test_web_search_enables_server_tool_invocations(google_client, google_api):
    google_client.send(
        model=MODEL, input="hi", tools=[WebSearchTool()],
        request_options={"tool_config": {"function_calling_config": {"mode": "AUTO"}}},
    )

    body = google_api.last_body
    assert body["tools"] == [{"googleSearch": {}}]
    assert body["toolConfig"] == {
        "includeServerSideToolInvocations": True,
        "functionCallingConfig": {"mode": "AUTO"},
    }


def test_tools_disable_the_sdks_automatic_function_calling(google_adapter):
    # Automatic function calling is a client-only config field.
    request = Request(model=payloads.MODEL, input=[], tools=[WebSearchTool()])

    assert google_adapter._build_request_kwargs(request)["config"]["automatic_function_calling"] == {"disable": True}


def test_provider_tool_is_sent_as_native_code_execution(google_client, google_api):
    tool = ProviderTool(provider="google", definition={"code_execution": {}})

    google_client.send(model=MODEL, input="hi", tools=[tool])

    assert google_api.last_body["tools"] == [{"codeExecution": {}}]


def test_provider_tool_for_another_provider_raises(google_client, google_api):
    tool = ProviderTool(provider="openai", definition={"type": "image_generation"})

    with pytest.raises(ValueError, match="'openai'"):
        google_client.send(model=MODEL, input="hi", tools=[tool])

    assert not google_api.requests


@pytest.mark.parametrize(
    ("tool", "match"),
    [
        (WebSearchTool(max_uses=1), "max_uses"),
        (WebSearchTool(allowed_domains=["python.org"]), "allowed_domains"),
        (WebSearchTool(user_location=UserLocation(city="Paris")), "user_location"),
        (WebSearchTool(blocked_domains=["example.com"]), "blocked_domains.*Gemini Enterprise"),
        (ComputerUseTool(), "computer use"),
        (ShellTool(), "shell tool"),
    ],
    ids=["max_uses", "allowed_domains", "user_location", "blocked_domains", "computer", "shell"],
)
def test_unsupported_tool_options_raise(google_client, google_api, tool, match):
    with pytest.raises(UnsupportedToolOptionError, match=match):
        google_client.send(model=MODEL, input="hi", tools=[tool])

    assert not google_api.requests


def test_request_options_merge_and_typed_parameters_win(google_client, google_api):
    google_client.send(
        model=MODEL,
        input="hi",
        instructions="Typed instructions.",
        max_tokens=100,
        tools=[WebSearchTool()],
        reasoning=ReasoningOptions(effort="high"),
        request_options={
            "config": {"temperature": 0.8, "top_p": 0.5},
            "temperature": 0.25,
            "system_instruction": "Native instructions.",
            "max_output_tokens": 5,
            "tools": [{"code_execution": {}}],
            "thinking_config": {"thinking_level": "LOW", "include_thoughts": True},
        },
    )

    body = google_api.last_body
    assert body["systemInstruction"]["parts"] == [{"text": "Typed instructions."}]
    assert body["tools"] == [{"googleSearch": {}}]
    assert body["generationConfig"] == {
        "maxOutputTokens": 100, "temperature": 0.25, "topP": 0.5,
        "thinkingConfig": {"thinking_level": "HIGH", "include_thoughts": True},
    }


def test_typed_sdk_thinking_config_keeps_other_native_fields(google_client, google_api):
    google_client.send(
        model=MODEL, input="hi", reasoning=ReasoningOptions(effort="high"),
        request_options={"thinking_config": types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW, include_thoughts=True)},
    )

    assert google_api.last_body["generationConfig"]["thinkingConfig"] == {
        "thinking_level": "HIGH", "include_thoughts": True,
    }


@pytest.mark.parametrize("key", ["model", "contents", "instructions"])
def test_reserved_request_options_raise(google_client, google_api, key):
    with pytest.raises(ValueError, match=key):
        google_client.send(model=MODEL, input="hi", request_options={key: "override"})

    assert not google_api.requests


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (ReasoningOptions(effort="minimal"), {"thinking_level": "MINIMAL"}),
        (ReasoningOptions(effort="low"), {"thinking_level": "LOW"}),
        (ReasoningOptions(effort="medium"), {"thinking_level": "MEDIUM"}),
        (ReasoningOptions(effort="high"), {"thinking_level": "HIGH"}),
        (ReasoningOptions(effort="extra_high"), {"thinking_level": "XHIGH"}),
        (ReasoningOptions(budget=2048), {"thinking_budget": 2048}),
        (ReasoningOptions(effort="none"), {"thinking_budget": 0}),
        (ReasoningOptions(mode="disabled"), {"thinking_budget": 0}),
        (ReasoningOptions(summary="auto"), {"include_thoughts": True}),
        (ReasoningOptions(summary="concise"), {"include_thoughts": True}),
        (ReasoningOptions(summary="detailed"), {"include_thoughts": True}),
        (ReasoningOptions(summary="omitted"), {"include_thoughts": False}),
        (
            ReasoningOptions(effort="high", native_options={"thinking_level": "LOW", "include_thoughts": True}),
            {"thinking_level": "HIGH", "include_thoughts": True},
        ),
    ],
    ids=[
        "minimal", "low", "medium", "high", "extra_high", "budget", "none", "disabled",
        "auto", "concise", "detailed", "omitted", "native_options",
    ],
)
def test_reasoning_options_are_sent_to_the_sdk(google_client, google_api, options, expected):
    google_client.send(model=MODEL, input="hi", reasoning=options)

    assert google_api.last_body["generationConfig"]["thinkingConfig"] == expected


@pytest.mark.parametrize(
    ("options", "match"),
    [
        (ReasoningOptions(effort="high", budget=1024), "not both"),
        (ReasoningOptions(summary="updates"), "reasoning summary"),
        (ReasoningOptions(effort="max"), "does not support effort"),
        (ReasoningOptions(mode="pro"), "does not support mode"),
    ],
    ids=["effort_and_budget", "updates", "max", "unsupported_mode"],
)
def test_unsupported_reasoning_options_raise(google_client, google_api, options, match):
    with pytest.raises(ValueError, match=match):
        google_client.send(model=MODEL, input="hi", reasoning=options)

    assert not google_api.requests
