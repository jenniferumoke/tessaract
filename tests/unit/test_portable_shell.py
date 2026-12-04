'''Shell calls your code ran (a local ShellTool) on one provider, continued on another.

    A call becomes the target's own client shell call when it has one and the request offers a local ShellTool,
    and otherwise a call to a function named "shell". Its ShellToolResult follows in the same form.
'''
import base64
import json

import pytest
from openai.types.responses import ResponseFunctionShellToolCall

from tessaract import (
    HistoryConversionError,
    HistoryConversionWarning,
    ShellCommandOutput,
    ShellTool,
    ShellToolResult,
    Tessaract,
    UserMessage,
    dump_history,
    load_history,
)
from tessaract.adapters.google.google_adapter import FOREIGN_THOUGHT_SIGNATURE
from tessaract.types.output_types import ComputerCallOutputItem, ShellCallOutputItem
from tests.fixtures import google as gemini
from tests.fixtures import openrouter as openrouter_payloads

ANTHROPIC_MESSAGE = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test",
    "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}

OPENAI_RESULT = ShellToolResult(call_id="call_1", output=[
    ShellCommandOutput(stdout="a.txt\n"),
    ShellCommandOutput(stderr="no such file", exit_code=2),
])
OPENAI_RESULT_JSON = [
    {"stdout": "a.txt\n", "stderr": "", "exit_code": 0},
    {"stdout": "", "stderr": "no such file", "exit_code": 2},
]

ANTHROPIC_RESULT = ShellToolResult(call_id="toolu_b", output=[ShellCommandOutput(stdout="a.txt\n")])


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


def _openai_history(openai_adapter) -> list:
    '''An OpenAI local shell call with two commands, and its result.'''
    native = ResponseFunctionShellToolCall.model_validate({
        "id": "sh_1", "call_id": "call_1", "type": "shell_call", "status": "completed",
        "environment": {"type": "local"},
        "action": {"commands": ["ls", "cat b.txt"], "timeout_ms": 5000, "max_output_length": 2000},
    })
    call = openai_adapter._normalize_output_item(native)
    assert isinstance(call, ShellCallOutputItem) and call.provider == "openai"
    return [UserMessage(content="List the files."), call, OPENAI_RESULT]


def _anthropic_history(multi_client, anthropic_api, tool_input=None) -> list:
    '''An Anthropic bash call, and its result.'''
    bash = {"type": "tool_use", "id": "toolu_b", "name": "bash", "input": tool_input or {"command": "ls"}}
    anthropic_api.message = {**ANTHROPIC_MESSAGE, "content": [bash], "stop_reason": "tool_use"}
    history: list = [UserMessage(content="List the files.")]
    response = multi_client.send(model="ant/claude-test", input=history, tools=[ShellTool()])
    [call] = response.output
    assert isinstance(call, ShellCallOutputItem) and call.provider == "anthropic"
    history.append(call)
    history.append(ANTHROPIC_RESULT if tool_input is None else ShellToolResult(call_id="toolu_b"))
    anthropic_api.message = ANTHROPIC_MESSAGE
    return history


def _openai_input(fake_openai) -> list:
    return fake_openai.responses.create.call_args.kwargs["input"]


# OpenAI -> Anthropic

def test_openai_shell_call_to_anthropic_with_a_shell_tool_is_a_bash_call(
    multi_client, openai_adapter, anthropic_api, replies,
):
    with pytest.warns(HistoryConversionWarning) as record:
        multi_client.send(model="ant/claude-test", input=_openai_history(openai_adapter), tools=[ShellTool()])

    assert anthropic_api.last_body["messages"][1:] == [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_1", "name": "bash", "input": {"command": "ls\ncat b.txt"}},
        ]},
        {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "call_1", "content": "a.txt\n\nno such file\nExit code: 2",
        }]},
    ]
    [warning] = record
    assert "Sent in a portable form: 1 shell_call." in str(warning.message)


def test_openai_shell_call_to_anthropic_without_a_shell_tool_is_a_function_call(
    multi_client, openai_adapter, anthropic_api, replies,
):
    with pytest.warns(HistoryConversionWarning, match="1 shell_call"):
        multi_client.send(model="ant/claude-test", input=_openai_history(openai_adapter))

    assert anthropic_api.last_body["messages"][1:] == [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_1", "name": "shell", "input": {"commands": ["ls", "cat b.txt"]}},
        ]},
        {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "call_1", "content": json.dumps(OPENAI_RESULT_JSON),
        }]},
    ]


# Anthropic -> OpenAI

def test_anthropic_bash_call_to_openai_with_a_shell_tool_is_a_shell_call(
    multi_client, anthropic_api, fake_openai,
):
    history = _anthropic_history(multi_client, anthropic_api)

    with pytest.warns(HistoryConversionWarning, match="1 shell_call"):
        multi_client.send(model="oai/gpt-test", input=history, tools=[ShellTool()])

    assert _openai_input(fake_openai)[1:] == [
        {"type": "shell_call", "call_id": "toolu_b", "action": {"commands": ["ls"]}, "status": "completed"},
        {"type": "shell_call_output", "call_id": "toolu_b", "output": [
            {"stdout": "a.txt\n", "stderr": "", "outcome": {"type": "exit", "exit_code": 0}},
        ]},
    ]


def test_anthropic_bash_call_to_openai_without_a_shell_tool_is_a_function_call(
    multi_client, anthropic_api, fake_openai,
):
    history = _anthropic_history(multi_client, anthropic_api)

    with pytest.warns(HistoryConversionWarning, match="1 shell_call"):
        multi_client.send(model="oai/gpt-test", input=history)

    assert _openai_input(fake_openai)[1:] == [
        {"type": "function_call", "call_id": "toolu_b", "name": "shell", "arguments": '{"commands": ["ls"]}'},
        {"type": "function_call_output", "call_id": "toolu_b",
         "output": '[{"stdout": "a.txt\\n", "stderr": "", "exit_code": 0}]'},
    ]


def test_an_anthropic_error_result_is_a_failed_command_on_openai(multi_client, anthropic_api, fake_openai):
    history = _anthropic_history(multi_client, anthropic_api)
    history[-1] = ShellToolResult(call_id="toolu_b", is_error=True)

    with pytest.warns(HistoryConversionWarning):
        multi_client.send(model="oai/gpt-test", input=history, tools=[ShellTool()])

    assert _openai_input(fake_openai)[-1]["output"] == [
        {"stdout": "", "stderr": "The command couldn't run.", "outcome": {"type": "exit", "exit_code": 1}},
    ]


def test_an_anthropic_restart_is_a_function_call_on_openai(multi_client, anthropic_api, fake_openai):
    '''OpenAI's shell_call has no restart, so even with a ShellTool it's sent as a function call.'''
    history = _anthropic_history(multi_client, anthropic_api, tool_input={"restart": True})

    with pytest.warns(HistoryConversionWarning):
        multi_client.send(model="oai/gpt-test", input=history, tools=[ShellTool()])

    assert _openai_input(fake_openai)[1:] == [
        {"type": "function_call", "call_id": "toolu_b", "name": "shell", "arguments": '{"restart": true}'},
        {"type": "function_call_output", "call_id": "toolu_b", "output": "tool has been restarted."},
    ]


# each -> Google

@pytest.mark.parametrize("source", ["openai", "anthropic"])
def test_shell_call_to_gemini_is_a_function_call(
    source, multi_client, openai_adapter, anthropic_api, google_api, replies,
):
    if source == "openai":
        history, call_id, commands = _openai_history(openai_adapter), "call_1", ["ls", "cat b.txt"]
        output = OPENAI_RESULT_JSON
    else:
        history, call_id, commands = _anthropic_history(multi_client, anthropic_api), "toolu_b", ["ls"]
        output = [{"stdout": "a.txt\n", "stderr": "", "exit_code": 0}]

    with pytest.warns(HistoryConversionWarning, match="1 shell_call"):
        multi_client.send(model="g/gemini-4-neon", input=history)

    assert google_api.last_body["contents"][1:] == [
        {"role": "model", "parts": [{
            "functionCall": {"id": call_id, "name": "shell", "args": {"commands": commands}},
            "thoughtSignature": base64.b64encode(FOREIGN_THOUGHT_SIGNATURE).decode(),
        }]},
        {"role": "user", "parts": [{
            "functionResponse": {"id": call_id, "name": "shell", "response": {"output": output}},
        }]},
    ]


# each -> OpenRouter

@pytest.mark.parametrize("source", ["openai", "anthropic"])
def test_shell_call_to_openrouter_is_a_function_call(
    source, multi_client, openai_adapter, anthropic_api, openrouter_api, replies,
):
    '''OpenRouter has no client shell, but a shell call in the history is only text to the model.'''
    if source == "openai":
        history, call_id, commands = _openai_history(openai_adapter), "call_1", ["ls", "cat b.txt"]
        output = OPENAI_RESULT_JSON
    else:
        history, call_id, commands = _anthropic_history(multi_client, anthropic_api), "toolu_b", ["ls"]
        output = [{"stdout": "a.txt\n", "stderr": "", "exit_code": 0}]

    with pytest.warns(HistoryConversionWarning, match="1 shell_call"):
        multi_client.send(model="or/qwen/qwen3-coder-next", input=history)

    assert openrouter_api.last_body["input"][1:] == [
        {"type": "function_call", "call_id": call_id, "name": "shell", "arguments": json.dumps({"commands": commands})},
        {"type": "function_call_output", "call_id": call_id, "output": json.dumps(output)},
    ]


def test_timed_out_commands_say_so(google_adapter):
    native = google_adapter.map_portable_shell_result(
        ShellToolResult(call_id="c", output=[ShellCommandOutput(stdout="partial", timed_out=True)]), "function",
    )

    assert native["parts"][0]["function_response"]["response"] == {
        "output": [{"stdout": "partial", "stderr": "", "timed_out": True}],
    }


# history saved and loaded

def test_a_saved_shell_history_converts(multi_client, anthropic_api, openrouter_api, replies):
    history = load_history(json.loads(json.dumps(dump_history(_anthropic_history(multi_client, anthropic_api)))))

    with pytest.warns(HistoryConversionWarning, match="1 shell_call"):
        multi_client.send(model="or/qwen/qwen3-coder-next", input=history)

    assert [item["type"] for item in openrouter_api.last_body["input"][1:]] == ["function_call", "function_call_output"]


# what isn't converted

def test_a_provider_shell_call_is_still_left_out(multi_client, openrouter_api, replies):
    call = ShellCallOutputItem(
        call_id="call_h", executed_by="provider", commands=["ls"], output=[ShellCommandOutput(stdout="a")],
        provider="openai", raw=[{"type": "shell_call"}, {"type": "shell_call_output"}],
    )

    with pytest.warns(HistoryConversionWarning) as record:
        multi_client.send(model="or/qwen/qwen3-coder-next", input=["hi", call])

    assert openrouter_api.last_body["input"] == [{"role": "user", "content": "hi"}]
    assert "Left out, since only the provider that produced them can read them: 1 shell_call." in str(
        record[0].message
    )


def test_a_native_shell_result_is_unchanged(multi_client, anthropic_api, fake_openai):
    '''A result whose call isn't in the input from another provider is sent natively, as before.'''
    multi_client.send(model="oai/gpt-test", input=[OPENAI_RESULT])

    assert _openai_input(fake_openai)[0]["type"] == "shell_call_output"


@pytest.mark.parametrize("target", ["g/gemini-4-neon", "ant/claude-test", "oai/gpt-test", "or/qwen/qwen3-coder-next"])
def test_computer_use_still_raises(multi_client, target):
    provider = "anthropic" if target.startswith("oai") else "openai"
    call = ComputerCallOutputItem(call_id="c1", actions=[], provider=provider, raw={"type": "computer_call"})

    with pytest.raises(HistoryConversionError, match=f"computer_call from {provider}"):
        multi_client.send(model=target, input=["hi", call])
