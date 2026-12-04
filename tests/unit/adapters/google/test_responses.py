import pytest

pytest.importorskip("google.genai")

from google.genai import types

from tessaract import FunctionToolResult
from tessaract.types.output_types import (
    AssistantMessage,
    FunctionCallOutputItem,
    ProviderOutputItem,
    ReasoningOutputItem,
    TextOutputItem,
    WebSearchCallOutputItem,
    WebSource,
)
from tessaract.types.response import GoogleResponse, IncompleteReason, ResponseStatus, Usage
from tests.fixtures import google as payloads

MODEL = f"g/{payloads.MODEL}"
QUESTION = "What's the temperature in Paris?"


def test_reasoning_and_function_call_are_normalized(google_client, google_api):
    google_api.responses = [payloads.response([payloads.THOUGHT, payloads.PARIS_CALL])]

    response = google_client.send(model=MODEL, input=QUESTION)

    assert isinstance(response, GoogleResponse)
    assert (response.id, response.model, response.provider) == ("r1", payloads.MODEL, "google")
    assert response.status is ResponseStatus.COMPLETED
    assert response.finish_reason == "STOP"
    assert response.incomplete_reason is None
    assert response.error is None
    assert response.usage == Usage(input_tokens=89, output_tokens=69, total_tokens=158, reasoning_tokens=50)
    assert isinstance(response.provider_usage, types.GenerateContentResponseUsageMetadata)
    assert response.provider_usage.candidates_token_count == 19

    reasoning, call = response.output
    assert isinstance(reasoning, ReasoningOutputItem)
    assert reasoning.text == payloads.THOUGHT["text"]
    assert reasoning.raw[0].thought is True
    assert isinstance(call, FunctionCallOutputItem)
    assert (call.call_id, call.name, call.arguments) == ("call_1", "get_weather", {"city": "Paris"})
    assert call.raw.thought_signature == b"signature"


def test_neighbouring_text_parts_are_one_assistant_message(google_client, google_api):
    google_api.responses = [payloads.response([{"text": "It's "}, {"text": "19C in Paris."}])]

    response = google_client.send(model=MODEL, input=QUESTION)

    [message] = response.output
    assert isinstance(message, AssistantMessage)
    assert isinstance(message.content, list)
    assert [item.text for item in message.content] == ["It's ", "19C in Paris."]
    assert response.output_text == "It's 19C in Paris."


def test_search_calls_are_paired_and_grounding_is_attached_to_the_last_call(google_client, google_api):
    search_1 = payloads.search_parts("c1", ["Python downloads"])
    search_2 = payloads.search_parts("c2", ["latest stable Python release", "Python release notes"])
    google_api.responses = [
        payloads.response(
            [*search_1, *search_2, {"text": payloads.ANSWER, "thoughtSignature": payloads.SIGNATURE}],
            grounding=payloads.GROUNDING,
        ),
    ]

    response = google_client.send(model=MODEL, input="Search for the latest stable Python release.")

    first, last, answer = response.output
    assert isinstance(first, WebSearchCallOutputItem)
    assert isinstance(last, WebSearchCallOutputItem)
    assert (first.call_id, first.queries, first.sources) == ("c1", ["Python downloads"], [])
    assert (last.call_id, last.status, last.provider) == ("c2", "completed", "google")
    assert last.queries == ["latest stable Python release", "Python release notes"]

    call_part, result_part = last.raw
    assert call_part.tool_call.id == result_part.tool_response.id == "c2"
    assert call_part.tool_call.args == {"queries": last.queries}
    assert result_part.tool_response.response == search_2[1]["toolResponse"]["response"]
    assert call_part.thought_signature == result_part.thought_signature == b"signature"

    assert isinstance(answer, AssistantMessage)
    assert isinstance(answer.content, list)
    [text] = answer.content
    expected_sources = [
        WebSource(url=chunk["web"]["uri"], title=chunk["web"]["title"])
        for chunk in payloads.GROUNDING["groundingChunks"]
    ]
    assert last.sources == expected_sources
    assert [(annotation.source, annotation.title) for annotation in text.annotations] == [
        (source.url, source.title) for source in expected_sources
    ]
    for annotation in text.annotations:
        assert (annotation.provider, annotation.provider_type) == ("google", "grounding_support")
        assert annotation.cited_text == payloads.ANSWER
        assert annotation.provider_metadata["end_index"] == len(payloads.ANSWER)
    assert response.usage is not None
    assert response.usage.server_tool_requests == {"web_search": 2}


def test_code_execution_parts_stay_native_and_tool_prompt_tokens_count_as_input(google_client, google_api):
    google_api.responses = [
        payloads.response(
            [payloads.EXECUTABLE_CODE, payloads.CODE_RESULT, {"text": payloads.CODE_OUTPUT.strip()}],
            usageMetadata=payloads.usage(toolUsePromptTokenCount=316, totalTokenCount=474),
        ),
    ]

    response = google_client.send(model=MODEL, input="Use code to compute 2**100.")

    code, result, message = response.output
    assert isinstance(code, ProviderOutputItem)
    assert code.provider_type == "executable_code"
    assert code.raw.executable_code.code == "print(2**100)"
    assert code.raw.executable_code.id == "x"
    assert code.raw.thought_signature == b"signature"
    assert isinstance(result, ProviderOutputItem)
    assert result.provider_type == "code_execution_result"
    assert result.raw.code_execution_result.id == "x"
    assert result.raw.code_execution_result.outcome == "OUTCOME_OK"
    assert result.raw.code_execution_result.output == payloads.CODE_OUTPUT
    assert isinstance(message, AssistantMessage)
    assert response.output_text == payloads.CODE_OUTPUT.strip()
    assert response.usage == Usage(input_tokens=405, output_tokens=69, total_tokens=474, reasoning_tokens=50)


@pytest.mark.parametrize(
    ("finish_reason", "incomplete_reason"),
    [("MAX_TOKENS", IncompleteReason.MAX_TOKENS), ("SAFETY", IncompleteReason.CONTENT_FILTER)],
)
def test_incomplete_finish_reasons(google_client, google_api, finish_reason, incomplete_reason):
    google_api.responses = [payloads.response([{"text": "partial"}], finish_reason=finish_reason)]

    response = google_client.send(model=MODEL, input="hi")

    assert isinstance(response, GoogleResponse)
    assert response.finish_reason == finish_reason
    assert response.status is ResponseStatus.INCOMPLETE
    assert response.incomplete_reason is incomplete_reason


def test_malformed_function_call_carries_the_finish_error(google_client, google_api):
    google_api.responses = [payloads.response([], finish_reason="MALFORMED_FUNCTION_CALL")]

    response = google_client.send(model=MODEL, input="hi")

    assert isinstance(response, GoogleResponse)
    assert response.finish_reason == "MALFORMED_FUNCTION_CALL"
    assert response.status is ResponseStatus.FAILED
    assert response.error is not None
    assert (response.error.code, response.error.message) == (
        "MALFORMED_FUNCTION_CALL", "MALFORMED_FUNCTION_CALL",
    )


def test_blocked_prompt_without_candidates_carries_an_error(google_client, google_api):
    google_api.responses = [
        payloads.response(
            [], candidates=[], usageMetadata=None,
            promptFeedback={"blockReason": "SAFETY", "blockReasonMessage": "The prompt was blocked."},
        ),
    ]

    response = google_client.send(model=MODEL, input="hi")

    assert isinstance(response, GoogleResponse)
    assert response.status is ResponseStatus.INCOMPLETE
    assert response.incomplete_reason is IncompleteReason.CONTENT_FILTER
    assert response.finish_reason is None
    assert response.output == []
    assert response.error is not None
    assert (response.error.code, response.error.message) == ("SAFETY", "The prompt was blocked.")


def test_function_call_without_an_id_can_be_replayed_with_its_generated_id(google_client, google_api):
    call_without_id = {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}
    google_api.responses = [payloads.response([call_without_id]), payloads.response([{"text": "19C"}])]

    response = google_client.send(model=MODEL, input=QUESTION)

    [call] = response.output
    assert isinstance(call, FunctionCallOutputItem)
    assert call.call_id
    assert call.raw.function_call.id == call.call_id

    google_client.send(
        model=MODEL, input=[QUESTION, call, FunctionToolResult(call_id=call.call_id, result="19C")],
    )

    model_turn, result_turn = google_api.last_body["contents"][1:]
    assert model_turn["parts"][0]["functionCall"]["id"] == call.call_id
    assert result_turn["parts"][0]["functionResponse"]["id"] == call.call_id


@pytest.mark.parametrize(
    ("result", "is_error", "wire_response"),
    [
        ({"temperature": 19}, False, {"temperature": 19}),
        ("19C", False, {"output": "19C"}),
        ("City not found", True, {"error": "City not found"}),
        ({"detail": "City not found"}, True, {"error": {"detail": "City not found"}}),
    ],
    ids=["dictionary", "string", "error_string", "error_dictionary"],
)
def test_signed_function_call_and_result_replay_in_separate_turns(
    google_client, google_api, result, is_error, wire_response,
):
    parts = [payloads.THOUGHT, payloads.PARIS_CALL]
    google_api.responses = [payloads.response(parts), payloads.response([{"text": "It's 19C."}])]

    response = google_client.send(model=MODEL, input=QUESTION)
    follow_up = google_client.send(
        model=MODEL,
        input=[QUESTION, *response.output, FunctionToolResult(call_id="call_1", result=result, is_error=is_error)],
    )

    assert follow_up.output_text == "It's 19C."
    assert google_api.last_body["contents"] == [
        {"role": "user", "parts": [{"text": QUESTION}]},
        {"role": "model", "parts": parts},
        {"role": "user", "parts": [
            {"functionResponse": {"id": "call_1", "name": "get_weather", "response": wire_response}},
        ]},
    ]


def test_parallel_function_results_share_one_user_turn(google_client, google_api):
    parts = [payloads.PARIS_CALL, payloads.ROME_CALL]
    google_api.responses = [payloads.response(parts), payloads.response([{"text": "19C and 22C."}])]

    question = "What's the weather in Paris and Rome?"
    response = google_client.send(model=MODEL, input=question)
    google_client.send(
        model=MODEL,
        input=[
            question, *response.output,
            FunctionToolResult(call_id="call_1", result="19C"),
            FunctionToolResult(call_id="call_2", result="22C"),
        ],
    )

    assert google_api.last_body["contents"][1:] == [
        {"role": "model", "parts": parts},
        {"role": "user", "parts": [
            {"functionResponse": {"id": "call_1", "name": "get_weather", "response": {"output": "19C"}}},
            {"functionResponse": {"id": "call_2", "name": "get_weather", "response": {"output": "22C"}}},
        ]},
    ]


def test_function_result_without_its_call_requires_an_explicit_name(google_client, google_api):
    result = FunctionToolResult(call_id="external_call", result={"temperature": 19})

    with pytest.raises(ValueError, match="No function call with call_id 'external_call'"):
        google_client.send(model=MODEL, input=[result])

    assert not google_api.requests
    named_result = result.model_copy(update={"provider_options": {"name": "get_weather"}})
    google_client.send(model=MODEL, input=[named_result])

    assert google_api.last_body["contents"] == [{"role": "user", "parts": [
        {"functionResponse": {"id": "external_call", "name": "get_weather", "response": {"temperature": 19}}},
    ]}]


def test_assistant_message_from_gemini_replays_all_native_text_parts(google_client, google_api):
    parts = [{"text": "It's "}, {"text": "19C.", "thoughtSignature": payloads.SIGNATURE}]
    google_api.responses = [payloads.response(parts), payloads.response([{"text": "Yes."}])]

    response = google_client.send(model=MODEL, input=QUESTION)
    google_client.send(model=MODEL, input=[QUESTION, *response.output, "Was that for Paris?"])

    assert google_api.last_body["contents"][1] == {"role": "model", "parts": parts}


def test_hand_written_assistant_message_replays_as_text(google_client, google_api):
    message = AssistantMessage(raw=None, content=TextOutputItem(raw=None, text="Hello!"))

    google_client.send(model=MODEL, input=["hi", message, "How are you?"])

    assert google_api.last_body["contents"][1] == {"role": "model", "parts": [{"text": "Hello!"}]}
