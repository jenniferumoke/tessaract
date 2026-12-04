'''Computer use calls on one provider, continued on another.

    A call becomes the target's own computer call when it has one, the request offers a ComputerUseTool and the
    actions (and, for OpenAI, the result) fit, and otherwise a call to a function named "computer". Its
    ComputerToolResult follows in the same form, screenshot included.
'''
import base64
import json
import warnings

import pytest
from openai.types.responses import ResponseComputerToolCall

from tessaract import (
    ComputerToolResult,
    ComputerUseTool,
    HistoryConversionWarning,
    Tessaract,
    UserMessage,
    dump_history,
    load_history,
)
from tessaract.adapters.google.google_adapter import FOREIGN_THOUGHT_SIGNATURE
from tessaract.types import computer_actions as actions
from tessaract.types.output_types import ComputerCallOutputItem, SafetyCheck
from tests.fixtures import google as gemini
from tests.fixtures import openrouter as openrouter_payloads

PNG = b"\x89PNG\r\n\x1a\nscreen"
PNG_B64 = base64.b64encode(PNG).decode()
PNG_URL = "data:image/png;base64," + PNG_B64
IMAGE_BLOCK = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64}}

ANTHROPIC_MESSAGE = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test",
    "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}

OPENAI_ACTIONS = [
    {"type": "click", "button": "left", "x": 10, "y": 20},
    {"type": "type", "text": "hello"},
]
OPENAI_ACTIONS_JSON = [
    {"type": "click", "x": 10, "y": 20, "button": "left", "clicks": 1, "modifiers": []},
    {"type": "type", "text": "hello"},
]


@pytest.fixture
def multi_client(google_provider, openrouter_provider, anthropic_provider, openai_provider):
    return Tessaract(providers={
        "g": google_provider, "or": openrouter_provider, "ant": anthropic_provider, "oai": openai_provider,
    })


@pytest.fixture
def replies(anthropic_api, google_api, openrouter_api):
    '''Every target answers with a plain message.'''
    anthropic_api.message = ANTHROPIC_MESSAGE
    google_api.responses = [gemini.response([{"text": "ok"}])]
    openrouter_api.responses = [openrouter_payloads.response([openrouter_payloads.message("ok")])]


def _openai_history(openai_adapter, native_actions=None, result=None, **fields) -> list:
    '''An OpenAI computer call with a batch of actions, and its screenshot result.'''
    native = ResponseComputerToolCall.model_validate({
        "id": "cu_1", "call_id": "call_1", "type": "computer_call", "status": "completed",
        "pending_safety_checks": [], "actions": native_actions or OPENAI_ACTIONS, **fields,
    })
    call = openai_adapter._normalize_output_item(native)
    assert isinstance(call, ComputerCallOutputItem) and call.provider == "openai"
    return [UserMessage(content="Fill in the form."), call, result or ComputerToolResult(call_id="call_1", screenshot=PNG)]


def _member(name, tool_input, id="toolu_c"):
    return {"type": "tool_use", "id": id, "name": name, "toolset_name": "computer", "input": tool_input}


def _anthropic_history(multi_client, anthropic_api, members=None, results=None) -> list:
    '''Anthropic computer calls, one action each, and their results.'''
    members = members or [_member("left_click", {"coordinate": [10, 20]})]
    anthropic_api.message = {**ANTHROPIC_MESSAGE, "content": members, "stop_reason": "tool_use"}
    history: list = [UserMessage(content="Fill in the form.")]
    response = multi_client.send(model="ant/claude-test", input=history, tools=[ComputerUseTool()])
    assert all(isinstance(call, ComputerCallOutputItem) and call.provider == "anthropic" for call in response.output)
    history.extend(response.output)
    history.extend(results or [ComputerToolResult(call_id=member["id"], screenshot=PNG) for member in members])
    anthropic_api.message = ANTHROPIC_MESSAGE
    return history


def _openai_input(fake_openai) -> list:
    return fake_openai.responses.create.call_args.kwargs["input"]


# OpenAI -> Anthropic

def test_a_batched_openai_call_is_split_into_toolset_calls(multi_client, openai_adapter, anthropic_api, replies):
    with pytest.warns(HistoryConversionWarning) as record:
        multi_client.send(model="ant/claude-test", input=_openai_history(openai_adapter), tools=[ComputerUseTool()])

    assert anthropic_api.last_body["messages"][1:] == [
        {"role": "assistant", "content": [
            _member("left_click", {"coordinate": [10, 20]}, id="call_1_0"),
            _member("type", {"text": "hello"}, id="call_1_1"),
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_1_0", "toolset_name": "computer",
             "content": [{"type": "text", "text": "OK"}]},
            {"type": "tool_result", "tool_use_id": "call_1_1", "toolset_name": "computer", "content": [IMAGE_BLOCK]},
        ]},
    ]
    [warning] = record
    assert "Sent in a portable form: 1 computer_call." in str(warning.message)


def test_a_single_openai_action_keeps_its_call_id(multi_client, openai_adapter, anthropic_api, replies):
    history = _openai_history(openai_adapter, native_actions=[{"type": "screenshot"}])

    with pytest.warns(HistoryConversionWarning, match="1 computer_call"):
        multi_client.send(model="ant/claude-test", input=history, tools=[ComputerUseTool()])

    assert anthropic_api.last_body["messages"][1:] == [
        {"role": "assistant", "content": [_member("screenshot", {}, id="call_1")]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_1", "toolset_name": "computer", "content": [IMAGE_BLOCK]},
        ]},
    ]


def test_openai_call_to_anthropic_without_a_computer_tool_is_a_function_call(
    multi_client, openai_adapter, anthropic_api, replies,
):
    with pytest.warns(HistoryConversionWarning, match="1 computer_call"):
        multi_client.send(model="ant/claude-test", input=_openai_history(openai_adapter))

    assert anthropic_api.last_body["messages"][1:] == [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_1", "name": "computer", "input": {"actions": OPENAI_ACTIONS_JSON}},
        ]},
        {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "text", "text": "OK"}, IMAGE_BLOCK],
        }]},
    ]


def test_a_screenshot_before_the_last_action_is_a_function_call_on_anthropic(
    multi_client, openai_adapter, anthropic_api, replies,
):
    '''Only the last split block gets the screenshot, and a screenshot action's result needs one.'''
    history = _openai_history(openai_adapter, native_actions=[{"type": "screenshot"}, {"type": "wait"}])

    with pytest.warns(HistoryConversionWarning):
        multi_client.send(model="ant/claude-test", input=history, tools=[ComputerUseTool()])

    [call] = anthropic_api.last_body["messages"][1]["content"]
    assert (call["name"], "toolset_name" in call) == ("computer", False)


def test_an_action_anthropic_cant_express_is_a_function_call(multi_client, openai_adapter, anthropic_api, replies):
    history = _openai_history(openai_adapter, native_actions=[
        {"type": "click", "button": "back", "x": 1, "y": 2}, {"type": "screenshot"},
    ])

    with pytest.warns(HistoryConversionWarning):
        multi_client.send(model="ant/claude-test", input=history, tools=[ComputerUseTool()])

    [call] = anthropic_api.last_body["messages"][1]["content"]
    assert call["name"] == "computer"
    assert [action["type"] for action in call["input"]["actions"]] == ["click", "screenshot"]


def test_openai_safety_checks_and_native_result_fields_are_left_out(
    multi_client, openai_adapter, anthropic_api, replies,
):
    check = SafetyCheck(id="sc_1", code="malicious_instructions", message="Careful")
    result = ComputerToolResult(
        call_id="call_1", screenshot=PNG, acknowledged_safety_checks=[check], provider_options={"id": "cuo_1"},
    )
    history = _openai_history(
        openai_adapter, native_actions=[{"type": "screenshot"}], result=result,
        pending_safety_checks=[check.model_dump()],
    )

    with pytest.warns(HistoryConversionWarning):
        multi_client.send(model="ant/claude-test", input=history, tools=[ComputerUseTool()])

    assert anthropic_api.last_body["messages"][2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "call_1", "toolset_name": "computer", "content": [IMAGE_BLOCK]},
    ]}


# Anthropic -> OpenAI

def test_anthropic_call_to_openai_with_a_computer_tool_is_a_computer_call(multi_client, anthropic_api, fake_openai):
    history = _anthropic_history(multi_client, anthropic_api)

    with pytest.warns(HistoryConversionWarning, match="1 computer_call"):
        multi_client.send(model="oai/gpt-test", input=history, tools=[ComputerUseTool()])

    assert _openai_input(fake_openai)[1:] == [
        {"type": "computer_call", "id": "cu_toolu_c", "call_id": "toolu_c", "status": "completed",
         "actions": [{"type": "click", "button": "left", "x": 10, "y": 20}], "pending_safety_checks": []},
        {"type": "computer_call_output", "call_id": "toolu_c",
         "output": {"type": "computer_screenshot", "image_url": PNG_URL}},
    ]


def test_anthropic_call_to_openai_without_a_computer_tool_is_a_function_call(
    multi_client, anthropic_api, fake_openai,
):
    history = _anthropic_history(multi_client, anthropic_api)

    with pytest.warns(HistoryConversionWarning, match="1 computer_call"):
        multi_client.send(model="oai/gpt-test", input=history)

    action = {"type": "click", "x": 10, "y": 20, "button": "left", "clicks": 1, "modifiers": []}
    assert _openai_input(fake_openai)[1:] == [
        {"type": "function_call", "call_id": "toolu_c", "name": "computer",
         "arguments": json.dumps({"actions": [action]})},
        {"type": "function_call_output", "call_id": "toolu_c", "output": [
            {"type": "input_text", "text": "OK"},
            {"type": "input_image", "image_url": PNG_URL, "detail": "auto"},
        ]},
    ]


def test_a_result_without_a_screenshot_is_a_function_call_on_openai(multi_client, anthropic_api, fake_openai):
    '''OpenAI needs a screenshot in every computer_call_output; Anthropic only for screenshot and zoom.'''
    history = _anthropic_history(
        multi_client, anthropic_api, members=[_member("key", {"text": "ctrl+s"})],
        results=[ComputerToolResult(call_id="toolu_c")],
    )

    with pytest.warns(HistoryConversionWarning):
        multi_client.send(model="oai/gpt-test", input=history, tools=[ComputerUseTool()])

    assert _openai_input(fake_openai)[1:] == [
        {"type": "function_call", "call_id": "toolu_c", "name": "computer", "arguments": json.dumps(
            {"actions": [{"type": "keypress", "keys": ["ctrl", "s"], "repeat": 1}]},
        )},
        {"type": "function_call_output", "call_id": "toolu_c", "output": "OK"},
    ]


@pytest.mark.parametrize("result, output", [
    (ComputerToolResult(call_id="toolu_c", is_error=True, output="No window"), '{"error": "No window"}'),
    (ComputerToolResult(call_id="toolu_c", is_error=True, output="No window", screenshot=PNG), [
        {"type": "input_text", "text": "Error: No window"},
        {"type": "input_image", "image_url": PNG_URL, "detail": "auto"},
    ]),
])
def test_an_anthropic_error_result_is_a_function_error_on_openai(
    result, output, multi_client, anthropic_api, fake_openai,
):
    history = _anthropic_history(multi_client, anthropic_api, results=[result])

    with pytest.warns(HistoryConversionWarning):
        multi_client.send(model="oai/gpt-test", input=history, tools=[ComputerUseTool()])

    assert _openai_input(fake_openai)[1]["type"] == "function_call"
    assert _openai_input(fake_openai)[2] == {"type": "function_call_output", "call_id": "toolu_c", "output": output}


def test_an_action_openai_cant_express_is_a_function_call(multi_client, anthropic_api, fake_openai):
    history = _anthropic_history(multi_client, anthropic_api, members=[_member("zoom", {"region": [0, 0, 10, 10]})])

    with pytest.warns(HistoryConversionWarning):
        multi_client.send(model="oai/gpt-test", input=history, tools=[ComputerUseTool()])

    assert [item["type"] for item in _openai_input(fake_openai)[1:]] == ["function_call", "function_call_output"]


def test_each_anthropic_call_keeps_its_own_form(multi_client, anthropic_api, fake_openai):
    '''Calls in one turn are converted one by one: a call that fits goes native, the other as a function.'''
    history = _anthropic_history(multi_client, anthropic_api, members=[
        _member("left_click", {"coordinate": [1, 2]}, id="toolu_1"),
        _member("cursor_position", {}, id="toolu_2"),
    ], results=[
        ComputerToolResult(call_id="toolu_1", screenshot=PNG),
        ComputerToolResult(call_id="toolu_2", output="(5, 6)"),
    ])

    with pytest.warns(HistoryConversionWarning) as record:
        multi_client.send(model="oai/gpt-test", input=history, tools=[ComputerUseTool()])

    assert [(item["type"], item["call_id"]) for item in _openai_input(fake_openai)[1:]] == [
        ("computer_call", "toolu_1"), ("function_call", "toolu_2"),
        ("computer_call_output", "toolu_1"), ("function_call_output", "toolu_2"),
    ]
    assert _openai_input(fake_openai)[-1]["output"] == "(5, 6)"
    assert "Sent in a portable form: 2 computer_call." in str(record[0].message)


# canonical actions to native ones

@pytest.mark.parametrize("action, native", [
    (actions.Click(x=1, y=2, button="middle", modifiers=["shift"]),
     [{"type": "click", "button": "wheel", "x": 1, "y": 2, "keys": ["shift"]}]),
    (actions.Click(x=1, y=2, clicks=2), [{"type": "double_click", "x": 1, "y": 2, "keys": None}]),
    (actions.KeyPress(keys=["Return"], repeat=2), [{"type": "keypress", "keys": ["Return"]}] * 2),
    (actions.Scroll(x=5, y=6, dy=-3, unit="clicks"),
     [{"type": "scroll", "x": 5, "y": 6, "scroll_x": 0, "scroll_y": -300}]),
    (actions.Wait(duration=1.5), [{"type": "wait"}]),
    (actions.Drag(path=[actions.Point(x=0, y=0), actions.Point(x=1, y=1), actions.Point(x=2, y=2)]),
     [{"type": "drag", "path": [{"x": 0, "y": 0}, {"x": 1, "y": 1}, {"x": 2, "y": 2}]}]),
    (actions.Click(clicks=3, x=1, y=2), None),
    (actions.Click(), None),
    (actions.Scroll(dy=3, unit="clicks"), None),
    (actions.HoldKey(keys=["shift"], duration=1), None),
    (actions.MouseDown(), None),
    (actions.CursorPosition(), None),
])
def test_actions_on_openai(openai_adapter, action, native):
    assert openai_adapter._native_computer_actions(action) == native


@pytest.mark.parametrize("action, native", [
    (actions.Click(x=1, y=2, clicks=3), [("triple_click", {"coordinate": [1, 2]})]),
    (actions.Click(modifiers=["ctrl"]), [("left_click", {"text": "ctrl"})]),
    (actions.Scroll(x=5, y=6, dx=250, dy=-40, unit="pixels"), [
        ("scroll", {"coordinate": [5, 6], "scroll_direction": "right", "scroll_amount": 2}),
        ("scroll", {"coordinate": [5, 6], "scroll_direction": "up", "scroll_amount": 1}),
    ]),
    (actions.KeyPress(keys=["ctrl", "s"]), [("key", {"text": "ctrl+s"})]),
    (actions.KeyPress(keys=["Down"], repeat=3), [("key", {"text": "Down", "repeat": 3})]),
    (actions.Wait(), [("wait", {"duration": 2.0})]),
    (actions.Drag(path=[actions.Point(x=0, y=0), actions.Point(x=5, y=5)]),
     [("left_click_drag", {"start_coordinate": [0, 0], "coordinate": [5, 5]})]),
    (actions.MouseDown(), [("left_mouse_down", {})]),
    (actions.Click(x=1, y=2, button="back"), None),
    (actions.Drag(path=[actions.Point(x=0, y=0)] * 3), None),
    (actions.MouseUp(button="right"), None),
    (actions.Scroll(unit="pixels"), None),
    (actions.ProviderComputerAction(provider_type="future", payload={}), None),
])
def test_actions_on_anthropic(anthropic_adapter, action, native):
    assert anthropic_adapter._native_computer_members(action) == native


# each -> Google

@pytest.mark.parametrize("source", ["openai", "anthropic"])
def test_computer_call_to_gemini_is_a_function_call_with_the_screenshot(
    source, multi_client, openai_adapter, anthropic_api, google_api, replies,
):
    if source == "openai":
        history, call_id, action_json = _openai_history(openai_adapter), "call_1", OPENAI_ACTIONS_JSON
    else:
        history, call_id = _anthropic_history(multi_client, anthropic_api), "toolu_c"
        action_json = [OPENAI_ACTIONS_JSON[0]]

    with pytest.warns(HistoryConversionWarning, match="1 computer_call"):
        multi_client.send(model="g/gemini-4-neon", input=history)

    assert google_api.last_body["contents"][1:] == [
        {"role": "model", "parts": [{
            "functionCall": {"id": call_id, "name": "computer", "args": {"actions": action_json}},
            "thoughtSignature": base64.b64encode(FOREIGN_THOUGHT_SIGNATURE).decode(),
        }]},
        {"role": "user", "parts": [{"functionResponse": {
            "id": call_id, "name": "computer", "response": {"output": "OK"},
            # the SDK sends function_response unchanged, so its parts keep their snake_case field names
            "parts": [{"inline_data": {"mime_type": "image/png", "data": PNG_B64}}],
        }}]},
    ]


def test_an_error_result_is_a_function_error_on_gemini(multi_client, anthropic_api, google_api, replies):
    history = _anthropic_history(
        multi_client, anthropic_api, results=[ComputerToolResult(call_id="toolu_c", is_error=True)],
    )

    with pytest.warns(HistoryConversionWarning):
        multi_client.send(model="g/gemini-4-neon", input=history)

    assert google_api.last_body["contents"][-1]["parts"][0]["functionResponse"]["response"] == {
        "error": "The computer actions failed.",
    }


# each -> OpenRouter

@pytest.mark.parametrize("source", ["openai", "anthropic"])
def test_computer_call_to_openrouter_is_a_function_call_with_the_screenshot(
    source, multi_client, openai_adapter, anthropic_api, openrouter_api, replies,
):
    '''OpenRouter has no computer use, but a computer call in the history is only text and images to the model.'''
    if source == "openai":
        history, call_id, action_json = _openai_history(openai_adapter), "call_1", OPENAI_ACTIONS_JSON
    else:
        history, call_id = _anthropic_history(multi_client, anthropic_api), "toolu_c"
        action_json = [OPENAI_ACTIONS_JSON[0]]

    with pytest.warns(HistoryConversionWarning, match="1 computer_call"):
        multi_client.send(model="or/qwen/qwen3-vl", input=history)

    assert openrouter_api.last_body["input"][1:] == [
        {"type": "function_call", "call_id": call_id, "name": "computer",
         "arguments": json.dumps({"actions": action_json})},
        {"type": "function_call_output", "call_id": call_id, "output": [
            {"type": "input_text", "text": "OK"},
            {"type": "input_image", "image_url": PNG_URL, "detail": "auto"},
        ]},
    ]


def test_a_provider_without_images_in_function_results_gets_a_placeholder(openai_adapter):
    from tessaract.adapters.adapter import SCREENSHOT_PLACEHOLDER, Adapter

    result = Adapter.portable_computer_function_result(
        openai_adapter, ComputerToolResult(call_id="c", screenshot=PNG, output="Clicked"),
    )

    assert result.result == f"Clicked\n{SCREENSHOT_PLACEHOLDER}"


# history saved and loaded

@pytest.mark.parametrize("target, tools, first_type", [
    ("oai/gpt-test", [ComputerUseTool()], "computer_call"),
    ("or/qwen/qwen3-vl", [], "function_call"),
])
def test_a_saved_computer_history_converts(
    target, tools, first_type, multi_client, anthropic_api, fake_openai, openrouter_api, replies,
):
    history = load_history(json.loads(json.dumps(dump_history(_anthropic_history(multi_client, anthropic_api)))))

    with pytest.warns(HistoryConversionWarning, match="1 computer_call"):
        multi_client.send(model=target, input=history, tools=tools)

    sent = _openai_input(fake_openai) if target.startswith("oai") else openrouter_api.last_body["input"]
    assert sent[1]["type"] == first_type
    # the screenshot survived the round trip
    assert PNG_URL in json.dumps(sent[2])


def test_a_saved_openai_history_splits_on_anthropic(multi_client, openai_adapter, anthropic_api, replies):
    history = load_history(json.loads(json.dumps(dump_history(_openai_history(openai_adapter)))))

    with pytest.warns(HistoryConversionWarning, match="1 computer_call"):
        multi_client.send(model="ant/claude-test", input=history, tools=[ComputerUseTool()])

    assert [block["id"] for block in anthropic_api.last_body["messages"][1]["content"]] == ["call_1_0", "call_1_1"]
    assert anthropic_api.last_body["messages"][2]["content"][-1]["content"] == [IMAGE_BLOCK]


# what is unchanged

def test_a_native_computer_result_is_unchanged(multi_client, fake_openai):
    '''A result whose call isn't in the input from another provider is sent natively, as before.'''
    multi_client.send(model="oai/gpt-test", input=[ComputerToolResult(call_id="call_9", screenshot=PNG)])

    assert _openai_input(fake_openai)[0]["type"] == "computer_call_output"


def test_a_same_provider_computer_history_is_replayed_without_a_warning(multi_client, anthropic_api, replies):
    history = _anthropic_history(multi_client, anthropic_api)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        multi_client.send(model="ant/claude-test", input=history, tools=[ComputerUseTool()])

    assert anthropic_api.last_body["messages"][1]["content"] == [_member("left_click", {"coordinate": [10, 20]})]
