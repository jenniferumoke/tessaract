"""Live computer use calls (a ComputerUseTool) made on one provider, continued on another. Skipped by default;
run with:

    ANTHROPIC_API_KEY=... OPENAI_API_KEY=... GOOGLE_API_KEY=... OPENROUTER_API_KEY=... \\
        uv run --all-extras pytest -m live tests/integration/test_live_portable_computer_use.py

Each test needs the keys of both its providers and skips without them. The source model is asked to take a
screenshot; no screen is ever touched: a call holding only screenshot (or wait) actions gets a canned PNG showing two
random coloured shapes, and any other action fails the test. The target then has to name them from that image.
Shapes rather than text, since models misread rendered digits often enough to make the tests flaky.

Models are the other live suites' defaults, overridden with the same variables: TESSARACT_LIVE_ANTHROPIC_MODEL,
TESSARACT_LIVE_OPENAI_MODEL, TESSARACT_LIVE_GOOGLE_MODEL, TESSARACT_LIVE_OPENROUTER_OPENAI_MODEL and
TESSARACT_LIVE_OPENROUTER_ANTHROPIC_MODEL. The OpenAI and Anthropic models must support computer use.
"""

import os
import random
import re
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
    "Take a screenshot of the screen. It shows two coloured shapes; name the colour and shape of each, left to right."
)
INSTRUCTIONS = (
    "Take at most one screenshot and do nothing else on the computer. If a screenshot is already in the "
    "conversation, answer from it without using the computer. Answer like: green square, black circle."
)
# actions that only look at the screen; the canned screenshot answers them, and anything else fails the test
SAFE_ACTIONS = {"screenshot", "wait"}
MAX_TOKENS = 2048

# the colours and shapes a screenshot can show; each screenshot has two, of different colours and shapes
COLOURS = {
    "red": (220, 30, 30), "green": (20, 150, 50), "blue": (30, 70, 220), "yellow": (245, 200, 0), "black": (0, 0, 0),
}
SHAPES = ("circle", "square", "triangle")
CELL, RADIUS = 320, 110  # each shape is centred in a CELL x CELL square

Figures = list[tuple[str, str]]  # (colour, shape), left to right


def _inside(shape: str, dx: int, dy: int) -> bool:
    '''Whether the point (dx, dy) from the shape's centre is inside it.'''
    if shape == "circle":
        return dx * dx + dy * dy <= RADIUS * RADIUS
    if shape == "square":
        return max(abs(dx), abs(dy)) <= RADIUS * 0.85
    # a triangle pointing up, its half-width growing from 0 at the top to RADIUS at the bottom
    return -RADIUS <= dy <= RADIUS and abs(dx) <= (dy + RADIUS) / 2


def _png(figures: Figures) -> bytes:
    '''An RGB PNG of the figures side by side on white, built with the standard library alone.'''
    width, height = CELL * len(figures), CELL

    rows = []
    for y in range(height):
        row = bytearray(b"\xff" * (width * 3))
        for i, (colour, shape) in enumerate(figures):
            centre_x = i * CELL + CELL // 2
            for x in range(i * CELL, (i + 1) * CELL):
                if _inside(shape, x - centre_x, y - CELL // 2):
                    row[x * 3:x * 3 + 3] = bytes(COLOURS[colour])
        rows.append(b"\x00" + bytes(row))  # filter type 0 per row

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )


def _figures() -> Figures:
    '''Two figures of different colours and shapes, at random: 60 possible screenshots.'''
    return list(zip(random.sample(list(COLOURS), 2), random.sample(SHAPES, 2)))


def _names(answer: str, figures: Figures) -> bool:
    '''Whether the answer names each figure ("red circle", "**Red** circle", ...), in order, left to right.'''
    text = answer.lower()
    found = [re.search(rf"\b{colour}\W+{shape}", text) for colour, shape in figures]
    return all(found) and [match.start() for match in found] == sorted(match.start() for match in found)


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
    '''Runs without keys: the PNG decodes to the expected size and colours, so a live failure isn't a broken image.'''
    png = _png([("red", "circle"), ("blue", "triangle")])
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", png[16:24])
    assert (width, height) == (2 * CELL, CELL)
    idat_length = struct.unpack(">I", png[33:37])[0]
    pixels = zlib.decompress(png[41:41 + idat_length])
    assert len(pixels) == height * (width * 3 + 1)

    def pixel(x: int, y: int) -> tuple[int, ...]:
        start = y * (width * 3 + 1) + 1 + x * 3
        return tuple(pixels[start:start + 3])

    assert pixel(CELL // 2, CELL // 2) == COLOURS["red"]  # the circle's centre
    assert pixel(CELL + CELL // 2, CELL // 2 + RADIUS - 5) == COLOURS["blue"]  # near the triangle's base
    assert pixel(CELL + CELL // 2 + RADIUS - 5, CELL // 2 - RADIUS + 5) == (255, 255, 255)  # beside its tip
    assert pixel(0, 0) == (255, 255, 255)


def test_answers_are_matched_to_the_figures():
    figures = [("red", "circle"), ("blue", "triangle")]
    assert _names("Red circle, blue triangle.", figures)
    assert _names("A **red** circle on the left and a blue triangle on the right", figures)
    assert not _names("blue triangle, red circle", figures)
    assert not _names("red circle, green triangle", figures)
    assert not _names("I can't see a screenshot.", figures)


def _computer_history(client: Tessaract, source: str, figures: Figures) -> tuple[list[InputItem], int]:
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
    history.extend(ComputerToolResult(call_id=call.call_id, screenshot=_png(figures)) for call in calls)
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


@pytest.mark.parametrize("offer_computer", [True, False], ids=["native-computer", "function-form"])
@pytest.mark.parametrize("source, target", [("openai", "anthropic"), ("anthropic", "openai")])
def test_computer_call_continues_on_openai_and_anthropic(clients, source, target, offer_computer):
    '''With a ComputerUseTool the call is replayed as the target's own computer call (on OpenAI, a computer_call
        with an id it never issued, cu_<call_id>); without any tools, as a call to a function named "computer"
        with the screenshot as an image in its result.
    '''
    source_client, target_client = clients(source), clients(target)
    figures = _figures()

    history, calls = _computer_history(source_client, source, figures)

    answer = _continue(target_client, target, history, calls, offer_computer=offer_computer)
    assert _names(answer, figures), f"expected {figures} named left to right, got {answer!r}"


@pytest.mark.parametrize("target", ["google", "openrouter-openai", "openrouter-anthropic"])
@pytest.mark.parametrize("source", ["openai", "anthropic"])
def test_computer_call_continues_as_a_function_call(clients, source, target):
    '''Gemini and OpenRouter always get the "computer" function form, the screenshot as an image in the function
        result (on Gemini, inline data in the function_response's parts); neither takes a ComputerUseTool.
    '''
    source_client = clients(source)
    target_client = clients(target.split("-")[0])
    figures = _figures()

    history, calls = _computer_history(source_client, source, figures)

    answer = _continue(target_client, target, history, calls, offer_computer=False)
    assert _names(answer, figures), f"expected {figures} named left to right, got {answer!r}"
