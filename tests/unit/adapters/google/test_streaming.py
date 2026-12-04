import json

import pytest

from tessaract import BadRequestError

pytest.importorskip("google.genai")

from google.genai.errors import APIError

from tessaract import WebSearchTool
from tessaract.types.output_types import AssistantMessage, WebSearchCallOutputItem
from tessaract.types.response import GoogleResponse, ResponseStatus, Usage
from tests.fixtures import google as payloads

MODEL = f"g/{payloads.MODEL}"
QUESTION = "What's the weather in Paris and Rome?"


def test_streaming_events_and_final_response_match_sync(google_client, google_api):
    text = {"text": "I'll check both cities.", "thoughtSignature": payloads.SIGNATURE}
    sync_parts = [payloads.THOUGHT, text, payloads.PARIS_CALL, payloads.ROME_CALL]
    chunks = [
        payloads.response([payloads.THOUGHT], finish_reason=None, usageMetadata=payloads.usage(
            candidatesTokenCount=0, thoughtsTokenCount=20, totalTokenCount=109,
        )),
        payloads.response([{"text": "I'll check "}], finish_reason=None, usageMetadata=payloads.usage(
            candidatesTokenCount=3, thoughtsTokenCount=50, totalTokenCount=142,
        )),
        payloads.response(
            [{"text": "both cities.", "thoughtSignature": payloads.SIGNATURE}], finish_reason=None,
            usageMetadata=payloads.usage(candidatesTokenCount=6, totalTokenCount=145),
        ),
        payloads.response([payloads.PARIS_CALL], finish_reason=None, usageMetadata=payloads.usage(
            candidatesTokenCount=10, totalTokenCount=149,
        )),
        payloads.response([payloads.ROME_CALL], finish_reason=None, usageMetadata=payloads.usage(
            candidatesTokenCount=16, totalTokenCount=155,
        )),
        payloads.response([{"text": ""}]),
    ]
    for chunk in chunks[1:]:
        del chunk["responseId"]
        del chunk["modelVersion"]
    google_api.responses = [payloads.response(sync_parts), chunks]

    sync = google_client.send(model=MODEL, input=QUESTION)
    events = list(google_client.send(model=MODEL, input=QUESTION, stream=True))

    request = google_api.requests[-1]
    assert request.method == "POST"
    assert request.url.path.endswith(f"/models/{payloads.MODEL}:streamGenerateContent")
    assert request.url.params["alt"] == "sse"
    assert [event.type for event in events] == [
        "response_started",
        "reasoning.started", "reasoning_summary.delta", "output_item.done",
        "text.delta", "text.delta", "output_item.done",
        "tool_call.started", "tool_arguments.delta", "output_item.done",
        "tool_call.started", "tool_arguments.delta", "output_item.done",
        "response.completed",
    ]
    [reasoning_started] = [event for event in events if event.type == "reasoning.started"]
    assert reasoning_started.output_index == 0
    [summary] = [event for event in events if event.type == "reasoning_summary.delta"]
    assert (summary.output_index, summary.delta) == (0, payloads.THOUGHT["text"])
    assert [
        (event.delta, event.provider, event.response_id, event.output_index)
        for event in events if event.type == "text.delta"
    ] == [("I'll check ", "google", "r1", 1), ("both cities.", "google", "r1", 1)]
    assert [
        (event.call_id, event.name, event.output_index) for event in events if event.type == "tool_call.started"
    ] == [("call_1", "get_weather", 2), ("call_2", "get_weather", 3)]
    assert [
        (event.output_index, json.loads(event.delta)) for event in events if event.type == "tool_arguments.delta"
    ] == [(2, {"city": "Paris"}), (3, {"city": "Rome"})]

    done = [event for event in events if event.type == "output_item.done"]
    assert [event.output_index for event in done] == [0, 1, 2, 3]
    assert [event.item for event in done] == sync.output
    message = done[1].item
    assert isinstance(message, AssistantMessage)
    assert isinstance(message.content, list)
    [part] = message.content
    assert part.text == text["text"]

    last = events[-1]
    assert last.type == "response.completed"
    response = last.response
    assert isinstance(response, GoogleResponse)
    assert (response.id, response.model) == (sync.id, sync.model)
    assert response.status is ResponseStatus.COMPLETED
    assert response.finish_reason == "STOP"
    assert response.output == sync.output
    assert response.usage == sync.usage == Usage(
        input_tokens=89, output_tokens=69, total_tokens=158, reasoning_tokens=50,
    )


def test_streaming_search_starts_before_the_completed_search_item(google_client, google_api):
    call, result = payloads.search_parts("c1", ["latest stable Python release"])
    text = {"text": payloads.ANSWER, "thoughtSignature": payloads.SIGNATURE}
    google_api.responses = [
        payloads.response([call, result, text], grounding=payloads.GROUNDING),
        [
            payloads.response([call], finish_reason=None),
            payloads.response([result], finish_reason=None),
            payloads.response([text], finish_reason=None),
            payloads.response([{"text": ""}], grounding=payloads.GROUNDING),
        ],
    ]

    kwargs = dict(model=MODEL, input="Search for the latest Python release.", tools=[WebSearchTool()])
    sync = google_client.send(**kwargs)
    events = list(google_client.send(**kwargs, stream=True))

    assert [event.type for event in events] == [
        "response_started", "server_tool_call.started", "output_item.done",
        "text.delta", "output_item.done", "response.completed",
    ]
    started, done = events[1:3]
    assert started.type == "server_tool_call.started"
    assert (started.name, started.call_id, started.output_index) == ("web_search", "c1", 0)
    assert done.type == "output_item.done"
    assert done.output_index == 0
    assert isinstance(done.item, WebSearchCallOutputItem)
    assert (done.item.call_id, done.item.status) == ("c1", "completed")
    assert done.item.queries == ["latest stable Python release"]

    last = events[-1]
    assert last.type == "response.completed"
    assert last.response.output == sync.output
    assert last.response.usage is not None
    assert last.response.usage.server_tool_requests == {"web_search": 1}


def test_grounding_from_a_chunk_before_the_finish_is_retained(google_client, google_api):
    call, result = payloads.search_parts("c1", ["latest stable Python release"])
    text = {"text": payloads.ANSWER}
    google_api.responses = [
        payloads.response([call, result, text], grounding=payloads.GROUNDING),
        [
            payloads.response([call, result], finish_reason=None),
            payloads.response([text], finish_reason=None, grounding=payloads.GROUNDING),
            payloads.response([{"text": ""}]),
        ],
    ]

    sync = google_client.send(model=MODEL, input="Search for Python.", tools=[WebSearchTool()])
    events = list(google_client.send(model=MODEL, input="Search for Python.", tools=[WebSearchTool()], stream=True))

    last = events[-1]
    assert last.type == "response.completed"
    assert last.response.output == sync.output


def test_finish_reason_is_retained_when_usage_arrives_after_the_candidate(google_client, google_api):
    google_api.responses = [[
        payloads.response([{"text": "19C and 22C."}], usageMetadata=None),
        {"usageMetadata": payloads.usage()},
    ]]

    events = list(google_client.send(model=MODEL, input=QUESTION, stream=True))

    last = events[-1]
    assert last.type == "response.completed"
    assert isinstance(last.response, GoogleResponse)
    assert last.response.usage == Usage(input_tokens=89, output_tokens=69, total_tokens=158, reasoning_tokens=50)
    assert last.response.output_text == "19C and 22C."
    assert last.response.finish_reason == "STOP"
    assert last.response.status is ResponseStatus.COMPLETED


def test_midstream_api_error_emits_response_failed(google_client, google_api):
    google_api.responses = [[
        payloads.response([{"text": "Partial answer"}], finish_reason=None),
        payloads.ERROR,
    ]]

    events = list(google_client.send(model=MODEL, input=QUESTION, stream=True))

    assert [event.type for event in events] == ["response_started", "text.delta", "response.failed"]
    failure = events[-1]
    assert failure.type == "response.failed"
    assert failure.message == "Invalid request."
    assert failure.error.code == "INVALID_ARGUMENT"
    assert isinstance(failure.raw_event, APIError)


@pytest.mark.parametrize("sse", [False, True], ids=["http_error", "first_sse_chunk"])
def test_api_error_before_the_first_content_chunk_raises(google_client, google_api, sse):
    google_api.responses = [[payloads.ERROR]] if sse else [payloads.ERROR]
    google_api.status_code = 200 if sse else 400

    events = google_client.send(model=MODEL, input=QUESTION, stream=True)
    with pytest.raises(BadRequestError, match="Invalid request.") as exc:
        next(events)

    assert exc.value.provider == "google"
    assert exc.value.status_code == 400
    assert exc.value.code == "INVALID_ARGUMENT"
    assert isinstance(exc.value.raw, APIError)
    assert exc.value.__cause__ is exc.value.raw
