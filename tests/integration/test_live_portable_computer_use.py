"""Live computer use calls (a ComputerUseTool) made on one provider, continued on another. Skipped by default;
run with:

    ANTHROPIC_API_KEY=... OPENAI_API_KEY=... GOOGLE_API_KEY=... OPENROUTER_API_KEY=... \\
        uv run --all-extras pytest -m live tests/integration/test_live_portable_computer_use.py

Each test needs the keys of both its providers and skips without them. The source model is asked to take a
screenshot; no screen is ever touched: a call holding only screenshot (or wait) actions gets a canned PNG showing a
random six-digit code, and any other action fails the test. The target then has to read the code from that image.

Models are the other live suites' defaults, overridden with the same variables: TESSARACT_LIVE_ANTHROPIC_MODEL,
TESSARACT_LIVE_OPENAI_MODEL, TESSARACT_LIVE_GOOGLE_MODEL, TESSARACT_LIVE_OPENROUTER_OPENAI_MODEL and
TESSARACT_LIVE_OPENROUTER_ANTHROPIC_MODEL. The OpenAI and Anthropic models must support computer use.
"""

import os
import secrets
import struct
import zlib
from collections.abc import Callable, Iterator

import pytest

from tessaract import (
    ComputerToolResult,
    ComputerUseTool,
    HistoryConversionWarning,
    Tessaract,
)
from tessaract.client import InputItem
from tessaract.types.output_types import ComputerCallOutputItem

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

QUESTION = (
    "Take a screenshot of the screen. It shows a six-digit code in large black digits; tell me exactly what it is."
)
INSTRUCTIONS = (
    "Take at most one screenshot and do nothing else on the computer. If a screenshot is already in the "
    "conversation, answer from it without using the computer. Answer in one short sentence."
)
# actions that only look at the screen; the canned screenshot answers them, and anything else fails the test
SAFE_ACTIONS = {"screenshot", "wait"}
MAX_TOKENS = 2048

# 5x7 bitmaps of the digits, one string per row, "#" for a set pixel
DIGITS = {
    "0": (" ### ", "#   #", "#  ##", "# # #", "##  #", "#   #", " ### "),
    "1": ("  #  ", " ##  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "),
    "2": (" ### ", "#   #", "    #", "   # ", "  #  ", " #   ", "#####"),
    "3": ("#####", "   # ", "  #  ", "   # ", "    #", "#   #", " ### "),
    "4": ("   # ", "  ## ", " # # ", "#  # ", "#####", "   # ", "   # "),
    "5": ("#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "),
    "6": ("  ## ", " #   ", "#    ", "#### ", "#   #", "#   #", " ### "),
    "7": ("#####", "    #", "   # ", "  #  ", " #   ", " #   ", " #   "),
    "8": (" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "),
    "9": (" ### ", "#   #", "#   #", " ####", "    #", "   # ", " ##  "),
}
SCALE = 16  # screen pixels per bitmap pixel


def _png(code: str) -> bytes:
    '''A grayscale PNG of code in large black digits on white, built with the standard library alone.'''
    margin, gap = 2, 1  # in bitmap pixels
    width = (margin * 2 + len(code) * 5 + (len(code) - 1) * gap) * SCALE
    height = (margin * 2 + 7) * SCALE

    rows = []
    for y in range(height):
        by = y // SCALE - margin
        row = bytearray(b"\xff" * width)
        if 0 <= by < 7:
            for i, digit in enumerate(code):
                for bx, pixel in enumerate(DIGITS[digit][by]):
                    if pixel == "#":
                        left = (margin + i * (5 + gap) + bx) * SCALE
                        row[left:left + SCALE] = b"\x00" * SCALE
        rows.append(b"\x00" + bytes(row))  # filter type 0 per row

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )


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


def test_canned_screenshot_is_a_valid_png():
    '''Runs without keys: the PNG decodes to the expected size, so a live failure isn't a broken image.'''
    png = _png("012345")
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", png[16:24])
    assert (width, height) == ((4 + 6 * 5 + 5) * SCALE, (4 + 7) * SCALE)
    idat_length = struct.unpack(">I", png[33:37])[0]
    pixels = zlib.decompress(png[41:41 + idat_length])
    assert len(pixels) == height * (width + 1)
    assert b"\x00" * SCALE in pixels and b"\xff" * SCALE in pixels


def _computer_history(client: Tessaract, source: str, code: str) -> tuple[list[InputItem], int]:
    '''Asks the source model for a screenshot, and answers its computer calls with the canned PNG, without running
        anything. Returns the history, ending with the results, and how many computer calls it holds.
    '''
    history: list[InputItem] = [QUESTION]
    response = client.send(
        model=MODELS[source], input=history, tools=[ComputerUseTool()], instructions=INSTRUCTIONS,
        max_tokens=MAX_TOKENS,
    )
    calls = [item for item in response.output if isinstance(item, ComputerCallOutputItem)]
    assert calls, f"expected a computer call, got {response.output}"
    for call in calls:
        assert call.provider == source
        actions = [action.type for action in call.actions]
        assert actions and set(actions) <= SAFE_ACTIONS, f"refusing to answer unexpected actions: {actions}"

    history.extend(response.output)
    history.extend(ComputerToolResult(call_id=call.call_id, screenshot=_png(code)) for call in calls)
    return history, len(calls)


def _continue(client: Tessaract, target: str, history: list[InputItem], calls: int, *, offer_computer: bool) -> str:
    with pytest.warns(
        HistoryConversionWarning, match=rf"Sent in a portable form: .*\b{calls} computer_call\b",
    ) as record:
        response = client.send(
            model=MODELS[target], input=history, tools=[ComputerUseTool()] if offer_computer else None,
            instructions=INSTRUCTIONS, max_tokens=MAX_TOKENS,
        )
    assert len([w for w in record if issubclass(w.category, HistoryConversionWarning)]) == 1
    assert not any(isinstance(item, ComputerCallOutputItem) for item in response.output), (
        f"expected an answer from the screenshot, got another call: {response.output}"
    )
    return response.output_text


def _code() -> str:
    return f"{secrets.randbelow(900_000) + 100_000}"


@pytest.mark.parametrize("offer_computer", [True, False], ids=["native-computer", "function-form"])
@pytest.mark.parametrize("source, target", [("openai", "anthropic"), ("anthropic", "openai")])
def test_computer_call_continues_on_openai_and_anthropic(clients, source, target, offer_computer):
    '''With a ComputerUseTool the call is replayed as the target's own computer call (on OpenAI, a computer_call
        with an id it never issued, cu_<call_id>); without any tools, as a call to a function named "computer"
        with the screenshot as an image in its result.
    '''
    source_client, target_client = clients(source), clients(target)
    code = _code()

    history, calls = _computer_history(source_client, source, code)

    assert code in _continue(target_client, target, history, calls, offer_computer=offer_computer)


@pytest.mark.parametrize("target", ["google", "openrouter-openai", "openrouter-anthropic"])
@pytest.mark.parametrize("source", ["openai", "anthropic"])
def test_computer_call_continues_as_a_function_call(clients, source, target):
    '''Gemini and OpenRouter always get the "computer" function form, the screenshot as an image in the function
        result (on Gemini, inline data in the function_response's parts); neither takes a ComputerUseTool.
    '''
    source_client = clients(source)
    target_client = clients(target.split("-")[0])
    code = _code()

    history, calls = _computer_history(source_client, source, code)

    assert code in _continue(target_client, target, history, calls, offer_computer=False)
