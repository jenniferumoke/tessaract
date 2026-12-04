'''Saving a history with dump_history and loading it with load_history.'''
import json

import pytest

from tessaract import (
    ComputerToolResult,
    FunctionToolResult,
    ProviderToolResult,
    ShellCommandOutput,
    ShellToolResult,
    SystemPrompt,
    UserMessage,
    dump_history,
    load_history,
)
from tessaract.types.output_types import (
    AssistantMessage,
    FunctionCallOutputItem,
    ProviderOutputItem,
    ReasoningOutputItem,
    TextOutputItem,
    WebSearchCallOutputItem,
    WebSource,
)


def _round_trip(history):
    '''Through a JSON string, as a file would.'''
    return load_history(json.loads(json.dumps(dump_history(history))))


def test_canonical_items_round_trip():
    history = [
        "a plain string",
        SystemPrompt(content="Be brief."),
        UserMessage(content=[{"type": "text", "text": "hi"}], cache=True),
        FunctionToolResult(call_id="c1", result={"temp": 19}, is_error=False, provider_options={"name": "weather"}),
        ShellToolResult(call_id="s1", output=[ShellCommandOutput(stdout="ok", exit_code=0)]),
        ProviderToolResult(provider="openai", item={"type": "apply_patch_call_output", "call_id": "p1"}),
        ReasoningOutputItem(id="r1", text="thinking", raw={"type": "reasoning", "id": "r1", "summary": []}),
        FunctionCallOutputItem(call_id="c1", name="weather", arguments={"city": "Paris"}, raw={"type": "function_call"}),
        WebSearchCallOutputItem(
            call_id="w1", status="completed", queries=["q"], sources=[WebSource(url="https://a.b")],
            provider="anthropic", raw=[{"type": "server_tool_use"}, {"type": "web_search_tool_result"}],
        ),
        ProviderOutputItem(provider_type="executable_code", raw={"executable_code": {"code": "print(1)"}}),
        AssistantMessage(content=[TextOutputItem(text="It is 19C.", raw={"type": "output_text"})], raw={"type": "message"}),
    ]

    loaded = _round_trip(history)

    assert loaded == history
    assert [type(item) for item in loaded] == [type(item) for item in history]


def test_screenshot_bytes_round_trip():
    png = b"\x89PNG\r\n\x1a\n\x00\xff"
    [loaded] = _round_trip([ComputerToolResult(call_id="c1", screenshot=png)])

    assert isinstance(loaded, ComputerToolResult)
    assert loaded.screenshot == png


def test_a_string_history():
    assert _round_trip("hello") == ["hello"]


def test_load_rejects_unknown_items():
    with pytest.raises(ValueError, match="unknown type"):
        load_history([{"type": "mystery"}])

    with pytest.raises(ValueError, match="not a saved item"):
        load_history([42])

    with pytest.raises(TypeError, match="dump_history"):
        load_history('[{"role": "user"}]')


def test_dump_rejects_things_that_arent_history_items():
    with pytest.raises(TypeError, match="Can't save"):
        dump_history([object()])  # type: ignore[list-item]


# --- native payloads ----------------------------------------------------------------

def test_openai_items_are_saved_in_their_wire_shape():
    '''Wire names (async, not async_), and no SDK-only fields such as a streamed call's parsed_arguments.'''
    from openai.types.responses.parsed_response import ParsedResponseFunctionToolCall
    from openai.types.responses import ResponseFunctionToolCall

    streamed = ParsedResponseFunctionToolCall(
        type="function_call", call_id="c1", name="weather", arguments='{"city":"Paris"}',
        parsed_arguments={"city": "Paris"}, id="fc_1", status="completed",
    )
    item = FunctionCallOutputItem(call_id="c1", name="weather", arguments={"city": "Paris"}, raw=streamed)

    [saved] = dump_history([item])

    assert saved["raw"] == {
        "type": "function_call", "call_id": "c1", "name": "weather", "arguments": '{"city":"Paris"}',
        "id": "fc_1", "status": "completed",
    }
    assert ResponseFunctionToolCall.model_validate(saved["raw"])


def _request_kwargs(client, prefix, history):
    request = client._build_request_model(
        model=f"{prefix}/test-model", provider=prefix, input=history, reasoning=None, max_tokens=None,
        tools=[], request_options={}, stream=False, instructions=None, cache=None,
    )
    return client.adapters[prefix]._build_request_kwargs(request)


def test_gemini_thought_signatures_survive(google_client):
    '''Gemini needs thought signatures replayed on their parts; they're bytes, saved as base64.'''
    from google.genai import types

    signature = b"\x00\xffsig"
    call_part = types.Part(
        function_call=types.FunctionCall(id="c1", name="weather", args={"city": "Paris"}), thought_signature=signature,
    )
    text_part = types.Part(text="It is 19C.", thought_signature=signature)
    history = [
        UserMessage(content="Weather in Paris?"),
        FunctionCallOutputItem(call_id="c1", name="weather", arguments={"city": "Paris"}, raw=call_part),
        FunctionToolResult(call_id="c1", result={"temp": 19}),
        AssistantMessage(content=[TextOutputItem(text="It is 19C.", raw=text_part)], raw=[text_part]),
        UserMessage(content="Thanks"),
    ]

    loaded = _round_trip(history)
    assert isinstance(loaded[1], FunctionCallOutputItem) and isinstance(loaded[1].raw, dict)

    contents = _request_kwargs(google_client, "g", loaded)["contents"]
    model_turns = [content for content in contents if content["role"] == "model"]

    # the function call, its name for the function response, and the message replayed as native parts
    [call_turn, message_turn] = model_turns
    assert types.Part.model_validate(call_turn["parts"][0]).thought_signature == signature
    assert message_turn["parts"][0].thought_signature == signature
    response_part = contents[2]["parts"][0]
    assert response_part["function_response"]["name"] == "weather"


def test_gemini_message_without_native_parts_falls_back_to_text(google_adapter):
    message = AssistantMessage(content=[TextOutputItem(text="hi", raw={"type": "output_text"})],
                               raw={"type": "message", "id": "msg_1"})

    assert google_adapter.map_assistant_message(message) == {"role": "model", "parts": [{"text": "hi"}]}


def test_anthropic_blocks_round_trip(anthropic_client):
    from anthropic.types import ThinkingBlock, ToolUseBlock

    thinking = ThinkingBlock(type="thinking", thinking="hmm", signature="sig")
    tool_use = ToolUseBlock(type="tool_use", id="t1", name="weather", input={"city": "Paris"})
    history = [
        UserMessage(content="Weather?"),
        ReasoningOutputItem(text="hmm", raw=thinking),
        FunctionCallOutputItem(call_id="t1", name="weather", arguments={"city": "Paris"}, raw=tool_use),
        FunctionToolResult(call_id="t1", result="19C"),
    ]

    messages = _request_kwargs(anthropic_client, "ant", _round_trip(history))["messages"]

    assert messages[1] == {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "hmm", "signature": "sig"},
        {"type": "tool_use", "id": "t1", "name": "weather", "input": {"city": "Paris"}},
    ]}
