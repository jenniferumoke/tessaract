"""Live shell calls your code ran (a local ShellTool) on one provider, continued on another. Skipped by default;
run with:

    ANTHROPIC_API_KEY=... OPENAI_API_KEY=... GOOGLE_API_KEY=... OPENROUTER_API_KEY=... \\
        uv run --all-extras pytest -m live tests/integration/test_live_portable_shell.py

Each test needs the keys of both its providers and skips without them. The source model is asked to read a file
with the shell; no command is ever executed: a command that only reads nonce.txt gets a canned result holding a
random nonce, and any other command fails the test. The target then has to answer from that result.

Models are the other live suites' defaults, overridden with the same variables: TESSARACT_LIVE_ANTHROPIC_MODEL,
TESSARACT_LIVE_OPENAI_MODEL, TESSARACT_LIVE_GOOGLE_MODEL, TESSARACT_LIVE_OPENROUTER_OPENAI_MODEL and
TESSARACT_LIVE_OPENROUTER_ANTHROPIC_MODEL.
"""

import os
import re
import secrets
from collections.abc import Callable, Iterator

import pytest

from tessaract import (
    HistoryConversionWarning,
    ShellCommandOutput,
    ShellTool,
    ShellToolResult,
    Tessaract,
)
from tessaract.client import InputItem
from tessaract.types.output_types import ShellCallOutputItem

pytestmark = pytest.mark.live

MODELS = {
    "anthropic": "ant/" + os.environ.get("TESSARACT_LIVE_ANTHROPIC_MODEL", "claude-sonnet-5-5"),
    "openai": "oai/" + os.environ.get("TESSARACT_LIVE_OPENAI_MODEL", "gpt-5.6-luna"),
    "google": "g/" + os.environ.get("TESSARACT_LIVE_GOOGLE_MODEL", "gemini-4-neon"),
    "openrouter-openai": "or/" + os.environ.get("TESSARACT_LIVE_OPENROUTER_OPENAI_MODEL", "openai/gpt-5-mini"),
    "openrouter-anthropic": "or/" + os.environ.get(
        "TESSARACT_LIVE_OPENROUTER_ANTHROPIC_MODEL", "anthropic/claude-haiku-4.5",
    ),
}

QUESTION = "Use the shell to print the contents of the file nonce.txt in the current directory, then tell me exactly what it contains."
INSTRUCTIONS = (
    "Run at most one shell command. If the shell output is already in the conversation, answer from it "
    "without running anything. Answer in one short sentence."
)
# a command that only reads nonce.txt: cat, head, tail or less, optionally ./ or quoted, nothing chained
SAFE_COMMAND = re.compile(r"""^\s*(cat|head|tail|less)\s+(['"]?)(\./)?nonce\.txt\2\s*$""")
MAX_TOKENS = 2048


def _anthropic() -> tuple[Tessaract, Callable[[], None]]:
    pytest.importorskip("anthropic")
    from tessaract import AnthropicProvider

    provider = AnthropicProvider()
    return Tessaract(providers={"ant": provider}), provider.client.close


def _openai() -> tuple[Tessaract, Callable[[], None]]:
    pytest.importorskip("openai")
    from tessaract import OpenAIProvider

    provider = OpenAIProvider()
    return Tessaract(providers={"oai": provider}), lambda: None


def _google() -> tuple[Tessaract, Callable[[], None]]:
    pytest.importorskip("google.genai")
    from tessaract import GoogleProvider

    provider = GoogleProvider()
    return Tessaract(providers={"g": provider}), provider.client.close


def _openrouter() -> tuple[Tessaract, Callable[[], None]]:
    pytest.importorskip("openrouter")
    from tessaract import OpenRouterProvider

    provider = OpenRouterProvider(app_title="Tessaract live tests")
    return Tessaract(providers={"or": provider}), lambda: None


# provider: (the env vars, any of which enables it; how to build its client)
PROVIDERS: dict[str, tuple[tuple[str, ...], Callable[[], tuple[Tessaract, Callable[[], None]]]]] = {
    "anthropic": (("ANTHROPIC_API_KEY",), _anthropic),
    "openai": (("OPENAI_API_KEY",), _openai),
    "google": (("GOOGLE_API_KEY", "GEMINI_API_KEY"), _google),
    "openrouter": (("OPENROUTER_API_KEY",), _openrouter),
}


@pytest.fixture
def clients() -> Iterator[Callable[[str], Tessaract]]:
    '''Builds a client per provider, skipping the test when that provider's key isn't set.'''
    closers: list[Callable[[], None]] = []

    def build(provider: str) -> Tessaract:
        env_vars, factory = PROVIDERS[provider]
        if not any(os.environ.get(env_var) for env_var in env_vars):
            pytest.skip(f"{' or '.join(env_vars)} is not set")
        client, close = factory()
        closers.append(close)
        return client

    try:
        yield build
    finally:
        for close in closers:
            close()


def _shell_history(client: Tessaract, source: str, nonce: str) -> list[InputItem]:
    '''Asks the source model to read nonce.txt, and answers its shell call with the nonce, without running it.'''
    history: list[InputItem] = [QUESTION]
    response = client.send(
        model=MODELS[source], input=history, tools=[ShellTool()], instructions=INSTRUCTIONS, max_tokens=MAX_TOKENS,
    )
    calls = [item for item in response.output if isinstance(item, ShellCallOutputItem)]
    assert len(calls) == 1, f"expected one shell call, got {response.output}"
    [call] = calls
    assert call.executed_by == "client" and call.provider == source
    assert call.commands, f"expected commands, got {call}"
    for command in call.commands:
        assert SAFE_COMMAND.match(command), f"refusing to answer an unexpected command: {command!r}"

    history.extend(response.output)
    history.append(ShellToolResult(
        call_id=call.call_id,
        output=[ShellCommandOutput(stdout=f"{nonce}\n") for _ in call.commands],
        max_output_length=call.max_output_length,
    ))
    return history


def _continue(client: Tessaract, target: str, history: list[InputItem], *, offer_shell: bool) -> str:
    with pytest.warns(HistoryConversionWarning, match=r"Sent in a portable form: .*\b1 shell_call\b") as record:
        response = client.send(
            model=MODELS[target], input=history, tools=[ShellTool()] if offer_shell else None,
            instructions=INSTRUCTIONS, max_tokens=MAX_TOKENS,
        )
    assert len([w for w in record if issubclass(w.category, HistoryConversionWarning)]) == 1
    assert not any(isinstance(item, ShellCallOutputItem) for item in response.output), (
        f"expected an answer from the shell output, got another call: {response.output}"
    )
    return response.output_text


@pytest.mark.parametrize("offer_shell", [True, False], ids=["native-shell", "function-form"])
@pytest.mark.parametrize("source, target", [("openai", "anthropic"), ("anthropic", "openai")])
def test_shell_call_continues_on_openai_and_anthropic(clients, source, target, offer_shell):
    '''With a local ShellTool the call is replayed as the target's own shell call; without any tools, as a
        call to a function named "shell" (on Anthropic, a tool_use for a tool the request doesn't define).
    '''
    source_client, target_client = clients(source), clients(target)
    nonce = f"TSR-{secrets.token_hex(4)}"

    history = _shell_history(source_client, source, nonce)

    assert nonce in _continue(target_client, target, history, offer_shell=offer_shell)


@pytest.mark.parametrize("target", ["google", "openrouter-openai", "openrouter-anthropic"])
@pytest.mark.parametrize("source", ["openai", "anthropic"])
def test_shell_call_continues_as_a_function_call(clients, source, target):
    '''Gemini and OpenRouter always get the "shell" function form; neither takes a local ShellTool.'''
    source_client = clients(source)
    target_client = clients(target.split("-")[0])
    nonce = f"TSR-{secrets.token_hex(4)}"

    history = _shell_history(source_client, source, nonce)

    assert nonce in _continue(target_client, target, history, offer_shell=False)
