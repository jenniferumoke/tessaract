"""Live Gemini round trips. Run with pytest -m live tests/integration/test_live_google.py.

Set GOOGLE_API_KEY or GEMINI_API_KEY. Override the model with TESSARACT_LIVE_GOOGLE_MODEL.
"""

import os
from collections.abc import Iterator

import pytest

pytest.importorskip("google.genai")

from tessaract import (
    FunctionTool,
    FunctionToolResult,
    GoogleProvider,
    InputSchema,
    Property,
    ProviderTool,
    ReasoningOptions,
    Tessaract,
    WebSearchTool,
)
from tessaract.client import InputItem
from tessaract.tools import Tool
from tessaract.types.output_types import FunctionCallOutputItem, ProviderOutputItem, WebSearchCallOutputItem
from tessaract.types.response import GoogleResponse, IncompleteReason, Response, ResponseStatus
from tessaract.types.streaming.event_types import StreamEventUnion

pytestmark = pytest.mark.live

WEATHER = FunctionTool(
    name="get_weather",
    description="Get the current temperature for a city.",
    input_schema=InputSchema(
        properties={"city": Property(type="string", description="City name, e.g. Paris.")},
        required=["city"],
        additionalProperties=False,
    ),
)
CODE = ProviderTool(provider="google", definition={"code_execution": {}})
REASONING = ReasoningOptions(effort="low", summary="auto")
TOOL_REASONING = ReasoningOptions(effort="medium", summary="auto")
QUESTION = "What's the current temperature in Paris? Use get_weather, then report its numeric result."
INSTRUCTIONS = "Use get_weather once for a weather question. If the result is already in the conversation, answer from it."
SEARCH_QUESTION = (
    "Use Google Search to verify the latest stable Python release. "
    "Cite the official Python website and answer in one sentence."
)


@pytest.fixture
def live() -> Iterator[tuple[Tessaract, str]]:
    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        pytest.skip("Neither GOOGLE_API_KEY nor GEMINI_API_KEY is set")

    provider = GoogleProvider()
    model = os.environ.get("TESSARACT_LIVE_GOOGLE_MODEL", "gemini-4-neon")
    try:
        yield Tessaract(providers={"g": provider}), f"g/{model}"
    finally:
        provider.client.close()


def _send(
    client: Tessaract,
    model: str,
    history: list[InputItem],
    tools: list[Tool],
    stream: bool,
    *,
    instructions: str | None = None,
    reasoning: ReasoningOptions = REASONING,
) -> tuple[Response, list[StreamEventUnion]]:
    result = client.send(
        model=model, input=history, tools=tools, reasoning=reasoning, max_tokens=4096,
        instructions=instructions, stream=stream,
    )
    if isinstance(result, Response):
        return result, []

    events = list(result)
    assert events, "Gemini returned an empty stream"
    last = events[-1]
    assert last.type == "response.completed", f"the stream ended with {last}"
    return last.response, events


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_reasoning_tool_call_round_trip(live, stream):
    client, model = live
    history: list[InputItem] = [QUESTION]

    response, events = _send(
        client, model, history, [WEATHER], stream, instructions=INSTRUCTIONS, reasoning=TOOL_REASONING,
    )

    assert response.status is ResponseStatus.COMPLETED
    assert response.usage is not None and response.usage.input_tokens > 0
    # Gemini can report thinking tokens without emitting a thought summary.
    has_summary = any(item.type == "reasoning" for item in response.output)
    assert has_summary or (response.usage.reasoning_tokens or 0) > 0
    calls = [item for item in response.output if isinstance(item, FunctionCallOutputItem)]
    [call] = calls
    assert call.name == "get_weather"
    assert call.arguments["city"].lower() == "paris"
    assert call.raw.thought_signature
    if stream:
        event_types = {event.type for event in events}
        assert {
            "response_started", "tool_call.started", "tool_arguments.delta", "output_item.done",
        } <= event_types
        if has_summary:
            assert {"reasoning.started", "reasoning_summary.delta"} <= event_types

    history.extend(response.output)
    history.append(FunctionToolResult(call_id=call.call_id, result={"city": "Paris", "temperature": "19C"}))

    follow_up, events = _send(
        client, model, history, [WEATHER], stream, instructions=INSTRUCTIONS, reasoning=TOOL_REASONING,
    )

    assert follow_up.status is ResponseStatus.COMPLETED
    assert "19" in follow_up.output_text
    if stream:
        assert "19" in "".join(event.delta for event in events if event.type == "text.delta")


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_web_search_round_trip(live, stream):
    client, model = live
    history: list[InputItem] = [SEARCH_QUESTION]

    response, events = _send(client, model, history, [WebSearchTool()], stream)

    searches = [item for item in response.output if isinstance(item, WebSearchCallOutputItem)]
    assert searches, response.output
    completed = [search for search in searches if search.status == "completed"]
    assert completed and completed[-1].sources, response.output
    assert response.usage is not None and response.usage.server_tool_requests is not None
    assert response.usage.server_tool_requests["web_search"] >= 1
    if stream:
        assert any(event.type == "server_tool_call.started" and event.name == "web_search" for event in events)

    history.extend(response.output)
    history.append("Based on the answer you just gave, name the programming language in one word.")

    follow_up, _ = _send(client, model, history, [WebSearchTool()], stream)

    assert follow_up.status is ResponseStatus.COMPLETED
    assert "python" in follow_up.output_text.lower()


def test_google_search_and_function_tool_in_one_request(live):
    client, model = live
    record_version = FunctionTool(
        name="record_python_version",
        description="Record the Python version verified on the official website.",
        input_schema=InputSchema(
            properties={"version": Property(type="string", description="Full version, including the patch number.")},
            required=["version"],
        ),
    )
    history: list[InputItem] = [
        "Use Google Search to verify the latest stable Python release on python.org. "
        "Then record the version with record_python_version."
    ]

    response, _ = _send(client, model, history, [WebSearchTool(), record_version], stream=False)

    assert any(isinstance(item, WebSearchCallOutputItem) for item in response.output), response.output
    [call] = [item for item in response.output if isinstance(item, FunctionCallOutputItem)]
    assert call.name == "record_python_version"
    assert call.arguments["version"]


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_code_execution_round_trip(live, stream):
    client, model = live
    history: list[InputItem] = ["Use the Python code execution tool to run print(2**100). Report its exact output."]

    response, _ = _send(client, model, history, [CODE], stream)

    native = [item for item in response.output if isinstance(item, ProviderOutputItem)]
    assert any(item.provider_type == "executable_code" for item in native), response.output
    results = [item for item in native if item.provider_type == "code_execution_result"]
    expected = str(2**100)
    assert any(expected in item.raw.code_execution_result.output for item in results), response.output
    assert expected in response.output_text.replace(",", "")

    history.extend(response.output)
    history.append("Repeat the exact integer printed by the preceding code execution, without separators.")

    follow_up, _ = _send(client, model, history, [CODE], stream)

    assert follow_up.status is ResponseStatus.COMPLETED
    assert expected in follow_up.output_text.replace(",", "")


def test_small_max_tokens_returns_an_incomplete_response(live):
    client, model = live

    response = client.send(
        model=model,
        input="Write a long story about a lighthouse, with ten chapters of at least one paragraph each.",
        max_tokens=8,
        reasoning=REASONING,
    )

    assert isinstance(response, GoogleResponse)
    assert response.status is ResponseStatus.INCOMPLETE
    assert response.incomplete_reason is IncompleteReason.MAX_TOKENS
    assert response.finish_reason == "MAX_TOKENS"


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_history_saved_mid_tool_call_resumes(live, stream):
    '''Saved to JSON between a function call and its result, the history keeps the thought signatures Gemini needs.'''
    import json

    from tessaract import dump_history, load_history

    client, model = live
    history: list[InputItem] = [QUESTION]
    response, _ = _send(client, model, history, [WEATHER], stream, instructions=INSTRUCTIONS, reasoning=TOOL_REASONING)
    history.extend(response.output)
    [call] = [item for item in response.output if isinstance(item, FunctionCallOutputItem)]

    loaded = load_history(json.loads(json.dumps(dump_history(history))))
    [loaded_call] = [item for item in loaded if isinstance(item, FunctionCallOutputItem)]
    assert loaded_call.call_id == call.call_id
    assert loaded_call.raw["thought_signature"]

    loaded.append(FunctionToolResult(call_id=call.call_id, result={"city": "Paris", "temperature": "19C"}))
    follow_up, _ = _send(client, model, loaded, [WEATHER], stream, instructions=INSTRUCTIONS, reasoning=TOOL_REASONING)

    assert follow_up.status is ResponseStatus.COMPLETED
    assert "19" in follow_up.output_text


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_api_errors_are_canonical(live, stream):
    from tessaract import AuthenticationError, NotFoundError

    client, model = live
    with pytest.raises(NotFoundError) as info:
        _send(client, "g/gemini-does-not-exist", ["hi"], [], stream)
    assert info.value.provider == "google" and info.value.status_code == 404

    bad_key = GoogleProvider(api_key="not-a-real-key")
    try:
        with pytest.raises(AuthenticationError):
            _send(Tessaract(providers={"g": bad_key}), model, ["hi"], [], stream)
    finally:
        bad_key.client.close()
