'''A history one provider produced, sent to another: items are converted, with a HistoryConversionWarning.'''
import base64
import json
import warnings

import pytest

from tessaract import (
    FunctionToolResult,
    HistoryConversionError,
    HistoryConversionWarning,
    Tessaract,
    UserMessage,
    dump_history,
    load_history,
)
from tessaract.adapters.google.google_adapter import FOREIGN_THOUGHT_SIGNATURE
from tessaract.types.output_types import (
    AssistantMessage,
    ComputerCallOutputItem,
    FunctionCallOutputItem,
    ProviderOutputItem,
    ReasoningOutputItem,
    TextOutputItem,
)
from tests.fixtures import google as gemini
from tests.fixtures import openrouter as openrouter_payloads

ANTHROPIC_MESSAGE = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test",
    "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


@pytest.fixture
def multi_client(google_provider, openrouter_provider, anthropic_provider, openai_provider):
    return Tessaract(providers={
        "g": google_provider, "or": openrouter_provider, "ant": anthropic_provider, "oai": openai_provider,
    })


def _gemini_turn(multi_client, google_api):
    '''A Gemini tool-call turn: a thought, a function call with a thought signature, then its result.'''
    google_api.responses = [gemini.response([gemini.THOUGHT, {"text": "Checking."}, gemini.PARIS_CALL])]
    history: list = [UserMessage(content="Weather in Paris?")]
    response = multi_client.send(model="g/gemini-4-neon", input=history)
    history.extend(response.output)
    history.append(FunctionToolResult(call_id="call_1", result={"temp": 19}))
    return history


def test_every_output_item_records_its_provider(multi_client, google_api):
    history = _gemini_turn(multi_client, google_api)

    assert [item.provider for item in history[1:-1]] == ["google", "google", "google"]
    message = next(item for item in history if isinstance(item, AssistantMessage))
    assert all(part.provider == "google" for part in message.content)  # type: ignore[union-attr]


def test_streamed_output_items_record_their_provider(multi_client, google_api):
    google_api.responses = [[gemini.response([{"text": "Hi"}])]]

    events = list(multi_client.send(model="g/gemini-4-neon", input="hi", stream=True))

    completed = next(event for event in events if event.type == "response.completed")
    assert [item.provider for item in completed.response.output] == ["google"]


def test_gemini_history_to_openrouter(multi_client, google_api, openrouter_api):
    history = _gemini_turn(multi_client, google_api)
    openrouter_api.responses = [openrouter_payloads.response([openrouter_payloads.message("19C in Paris.")])]

    with pytest.warns(HistoryConversionWarning) as record:
        response = multi_client.send(model="or/qwen/qwen3-coder-next", input=history)

    assert response.output_text == "19C in Paris."
    assert openrouter_api.last_body["input"] == [
        {"role": "user", "content": "Weather in Paris?"},
        {"type": "message", "role": "assistant", "content": "Checking."},
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": '{"temp": 19}'},
    ]
    [warning] = record
    assert str(warning.message) == (
        "The input has items from google; they were converted for openrouter. Sent in a portable form: "
        "1 function_call, 1 message. Left out, since only the provider that produced them can read them: "
        "1 reasoning. See tessaract.HistoryConversionWarning."
    )
    # the warning points at the caller's send(), not at Tessaract's internals
    assert warning.filename == __file__


def test_openrouter_history_to_gemini_gets_a_thought_signature(multi_client, openrouter_api, google_api):
    openrouter_api.responses = [openrouter_payloads.response([
        openrouter_payloads.OPEN_MODEL_REASONING, openrouter_payloads.WEATHER_CALL,
    ])]
    history: list = [UserMessage(content="Weather in Paris?")]
    history.extend(multi_client.send(model="or/qwen/qwen3-coder-next", input=history).output)
    history.append(FunctionToolResult(call_id="call_1", result={"temp": 19}))

    with pytest.warns(HistoryConversionWarning, match="1 reasoning"):
        multi_client.send(model="g/gemini-4-neon", input=history)

    contents = google_api.last_body["contents"]
    assert contents[1] == {"role": "model", "parts": [{
        "functionCall": {"id": "call_1", "name": "get_weather", "args": {"city": "Paris"}},
        "thoughtSignature": base64.b64encode(FOREIGN_THOUGHT_SIGNATURE).decode(),
    }]}
    # the function response still gets its name from the converted call
    assert contents[2]["parts"][0]["functionResponse"]["name"] == "get_weather"


def test_gemini_history_to_anthropic(multi_client, google_api, anthropic_api):
    history = _gemini_turn(multi_client, google_api)
    anthropic_api.message = ANTHROPIC_MESSAGE

    with pytest.warns(HistoryConversionWarning):
        multi_client.send(model="ant/claude-test", input=history)

    assert anthropic_api.last_body["messages"][1:] == [
        {"role": "assistant", "content": [
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": '{"temp": 19}'}]},
    ]


def test_gemini_history_to_openai(multi_client, google_api, fake_openai):
    history = _gemini_turn(multi_client, google_api)

    with pytest.warns(HistoryConversionWarning):
        multi_client.send(model="oai/gpt-test", input=history)

    sent = fake_openai.responses.create.call_args.kwargs["input"]
    assert sent[1:3] == [
        {"role": "assistant", "content": "Checking."},
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
    ]


def test_native_history_sends_no_warning(multi_client, google_api):
    history = _gemini_turn(multi_client, google_api)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        multi_client.send(model="g/gemini-4-neon", input=history)

    # the thought and the signed call are replayed unchanged
    model_parts = google_api.last_body["contents"][1]["parts"]
    assert model_parts[0]["thought"] is True
    assert model_parts[2]["thoughtSignature"] == gemini.SIGNATURE


def test_items_without_a_provider_are_replayed_natively(openrouter_client, openrouter_api):
    '''Items built by hand, or saved before items recorded their provider, are treated as native.'''
    call = FunctionCallOutputItem(call_id="call_1", name="get_weather", raw=openrouter_payloads.WEATHER_CALL)
    openrouter_api.responses = [openrouter_payloads.response([openrouter_payloads.message("ok")])]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        openrouter_client.send(model="or/qwen/qwen3-coder-next", input=["hi", call])

    assert openrouter_api.last_body["input"][1]["id"] == "fc_1"


def test_the_warning_can_refuse_the_conversion(multi_client, google_api, openrouter_api):
    history = _gemini_turn(multi_client, google_api)
    requests = len(openrouter_api.requests)

    with warnings.catch_warnings():
        warnings.simplefilter("error", HistoryConversionWarning)
        with pytest.raises(HistoryConversionWarning):
            multi_client.send(model="or/qwen/qwen3-coder-next", input=history)

    assert len(openrouter_api.requests) == requests


def test_a_call_with_no_portable_form_raises(multi_client):
    call = ComputerCallOutputItem(call_id="c1", actions=[], provider="openai", raw={"type": "computer_call"})

    with pytest.raises(HistoryConversionError, match="computer_call from openai"):
        multi_client.send(model="g/gemini-4-neon", input=["hi", call])


def test_empty_messages_are_left_out(google_adapter):
    message = AssistantMessage(content=[TextOutputItem(text="", raw=None)], raw=None, provider="openai")
    assert google_adapter.map_foreign_item(message) is None
    assert google_adapter.map_foreign_item(ReasoningOutputItem(raw={}, provider="openai")) is None


def test_the_provider_is_saved_with_the_history(multi_client, google_api, openrouter_api):
    history = load_history(json.loads(json.dumps(dump_history(_gemini_turn(multi_client, google_api)))))
    openrouter_api.responses = [openrouter_payloads.response([openrouter_payloads.message("ok")])]

    assert history[1].provider == "google"  # type: ignore[union-attr]
    with pytest.warns(HistoryConversionWarning):
        multi_client.send(model="or/qwen/qwen3-coder-next", input=history)


def test_a_native_message_with_a_refusal_keeps_its_text(google_adapter):
    '''OpenAI and OpenRouter keep a message with a refusal part native, as a ProviderOutputItem.'''
    from openai.types.responses import ResponseOutputMessage

    native = ResponseOutputMessage.model_validate({
        "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
        "content": [
            {"type": "output_text", "text": "Here is part of it. ", "annotations": []},
            {"type": "refusal", "refusal": "I can't help with the rest."},
        ],
    })
    item = ProviderOutputItem(provider_type="message", raw=native, provider="openai")

    assert google_adapter.map_foreign_item(item) == {
        "role": "model", "parts": [{"text": "Here is part of it. I can't help with the rest."}],
    }
    # a saved history holds the same message as a dict
    saved = ProviderOutputItem(provider_type="message", raw=native.model_dump(mode="json"), provider="openai")
    assert google_adapter.map_foreign_item(saved) == google_adapter.map_foreign_item(item)
