"""Gemini agents built on Tessaract, run as a self-check of the Google integration.

Four small agents, each run against the real API with its checks:

    tools      reasoning + function calling over several steps and turns (thought signatures replayed)
    stream     the same agent, streaming reasoning summaries, text and tool calls
    research   Google Search (run by Gemini) combined with a function tool your code runs
    code       Gemini code execution, a native tool sent with ProviderTool

Run all of them:
    export GEMINI_API_KEY=...
    uv run --extra google python examples/gemini_agent.py

Run some, or chat with the tool agent:
    uv run --extra google python examples/gemini_agent.py research code
    uv run --extra google python examples/gemini_agent.py --chat

TESSARACT_MODEL picks the model, e.g. g/gemini-4-carbon (default g/gemini-4-neon).
"""

import os
import sys
from collections.abc import Callable

from tessaract import (
    FunctionTool,
    FunctionToolResult,
    GoogleProvider,
    InputSchema,
    Property,
    ProviderTool,
    ReasoningOptions,
    Tessaract,
    UserMessage,
    WebSearchTool,
)

MODEL = os.environ.get("TESSARACT_MODEL", "g/gemini-4-neon")
MAX_STEPS = 10
MAX_TOKENS = 8_000
REASONING = ReasoningOptions(effort="low", summary="auto")

client = Tessaract(providers={"g": GoogleProvider()})  # reads GOOGLE_API_KEY or GEMINI_API_KEY


# --- Tools your code runs -------------------------------------------------------

WEATHER = {"paris": 19, "lagos": 31, "amsterdam": 14, "tokyo": 22}


def get_weather(city: str) -> dict:
    temp = WEATHER.get(city.lower())
    if temp is None:
        raise ValueError(f"No weather data for {city!r}")
    return {"city": city, "temperature_c": temp}


def convert_temperature(celsius: float) -> dict:
    return {"celsius": celsius, "fahrenheit": round(celsius * 9 / 5 + 32, 1)}


FINDINGS: list[dict] = []


def save_finding(fact: str, url: str) -> str:
    FINDINGS.append({"fact": fact, "url": url})
    return f"Saved finding #{len(FINDINGS)}."


FUNCTIONS: dict[str, Callable] = {
    "get_weather": get_weather,
    "convert_temperature": convert_temperature,
    "save_finding": save_finding,
}

WEATHER_TOOLS = [
    FunctionTool(
        name="get_weather",
        description="Get the current temperature in Celsius for a city.",
        input_schema=InputSchema(
            properties={"city": Property(type="string", description="City name, e.g. Paris.")},
            required=["city"],
        ),
    ),
    FunctionTool(
        name="convert_temperature",
        description="Convert a temperature from Celsius to Fahrenheit.",
        input_schema=InputSchema(
            properties={"celsius": Property(type="number")},
            required=["celsius"],
        ),
    ),
]

SAVE_FINDING = FunctionTool(
    name="save_finding",
    description="Save one fact you will rely on, with the URL of the page it came from.",
    input_schema=InputSchema(
        properties={
            "fact": Property(type="string", description="The fact, in one sentence."),
            "url": Property(type="string", description="The source URL."),
        },
        required=["fact", "url"],
    ),
)


def execute(call) -> FunctionToolResult:
    """Runs one function call; an exception goes back to the model as an error."""
    fn = FUNCTIONS.get(call.name)
    if fn is None:
        return FunctionToolResult(call_id=call.call_id, result=f"Unknown tool {call.name!r}", is_error=True)
    try:
        return FunctionToolResult(call_id=call.call_id, result=fn(**call.arguments))
    except Exception as exc:
        return FunctionToolResult(call_id=call.call_id, result=str(exc), is_error=True)


# --- Agent loops -----------------------------------------------------------------

def run_turn(history: list, user_text: str, tools: list, instructions: str, log: list) -> str:
    """Runs the model until it stops calling tools. log collects what happened, for the checks."""
    history.append(UserMessage(content=user_text))

    for _ in range(MAX_STEPS):
        response = client.send(
            model=MODEL, input=history, tools=tools, reasoning=REASONING,
            instructions=instructions, max_tokens=MAX_TOKENS,
        )
        if response.status != "completed":
            raise RuntimeError(f"Response {response.status}: {response.error}")

        history.extend(response.output)
        log.extend(response.output)

        for item in response.output:
            match item.type:
                case "reasoning" if item.text:
                    print(f"  [thinking] {str(item.text).strip()[:160]}")
                case "web_search_call":
                    print(f"  [search] {item.queries} -> {len(item.sources)} sources")
                case "provider_output":
                    print(f"  [{item.provider_type}] {_provider_summary(item)}")

        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            return response.output_text

        for call in calls:
            result = execute(call)
            print(f"  [tool] {call.name}({call.arguments}) -> {result.result}")
            history.append(result)

    raise RuntimeError("Stopped: too many tool-calling steps.")


def run_turn_streaming(history: list, user_text: str, tools: list, instructions: str, log: list) -> str:
    """The streaming version of run_turn. log collects the stream event types."""
    history.append(UserMessage(content=user_text))

    for _ in range(MAX_STEPS):
        completed = None
        text = ""

        for event in client.send(
            model=MODEL, input=history, tools=tools, reasoning=REASONING,
            instructions=instructions, max_tokens=MAX_TOKENS, stream=True,
        ):
            log.append(event.type)
            match event.type:
                case "reasoning.started":
                    print("  [thinking] ", end="", flush=True)
                case "reasoning_summary.delta":
                    print(event.delta.replace("\n", " ")[:80], end="", flush=True)
                case "text.delta":
                    text += event.delta
                    print(event.delta, end="", flush=True)
                case "tool_call.started":
                    print(f"\n  [tool] calling {event.name}...", flush=True)
                case "response.failed":
                    raise RuntimeError(f"Response failed: {event.message}")
                case "response.completed":
                    completed = event.response

        if completed is None:
            raise RuntimeError("Stream ended without a response.completed event")
        print()

        history.extend(completed.output)
        calls = [item for item in completed.output if item.type == "function_call"]
        if not calls:
            return text

        for call in calls:
            result = execute(call)
            print(f"  [tool] {call.name}({call.arguments}) -> {result.result}")
            history.append(result)

    raise RuntimeError("Stopped: too many tool-calling steps.")


def _provider_summary(item) -> str:
    part = item.raw
    if item.provider_type == "executable_code":
        return part.executable_code.code.strip().replace("\n", "; ")[:120]
    if item.provider_type == "code_execution_result":
        return (part.code_execution_result.output or "").strip()[:120]
    return ""


# --- Scenarios with checks ----------------------------------------------------

WEATHER_INSTRUCTIONS = "You are a weather assistant. Always use the tools for temperatures; never guess. Be brief."


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"  ok: {message}")


def scenario_tools() -> None:
    history: list = []
    log: list = []

    answer = run_turn(history, "What's the temperature in Paris and in Lagos, in Fahrenheit?", WEATHER_TOOLS, WEATHER_INSTRUCTIONS, log)
    print(f"agent > {answer}")
    calls = [item for item in log if item.type == "function_call"]
    check({"get_weather", "convert_temperature"} <= {call.name for call in calls}, "called both weather tools")
    check("66" in answer and "87" in answer, "answered with both Fahrenheit temperatures (66.2F, 87.8F)")

    # a second turn: the earlier tool calls and their thought signatures are replayed
    answer = run_turn(history, "Which of the two cities is warmer? Answer with the city name only.", WEATHER_TOOLS, WEATHER_INSTRUCTIONS, log)
    print(f"agent > {answer}")
    check("lagos" in answer.lower(), "follow-up turn used the history")

    # a tool error goes back to the model as an error result
    answer = run_turn(history, "And the temperature in Atlantis?", WEATHER_TOOLS, WEATHER_INSTRUCTIONS, log)
    print(f"agent > {answer}")
    check(bool(answer), "recovered from a tool error")


def scenario_stream() -> None:
    history: list = []
    log: list = []

    answer = run_turn_streaming(history, "What's the temperature in Tokyo, in Fahrenheit?", WEATHER_TOOLS, WEATHER_INSTRUCTIONS, log)
    check({"response_started", "tool_call.started", "tool_arguments.delta", "output_item.done", "response.completed"} <= set(log), "streamed the expected events")
    check("71.6" in answer or "72" in answer, "answered 71.6F from the tool results")


def scenario_research() -> None:
    FINDINGS.clear()
    history: list = []
    log: list = []
    instructions = (
        "You are a research assistant. Search the web, then call save_finding once for each fact you rely on, "
        "with its URL. Finish with a two-sentence answer."
    )

    answer = run_turn(history, "What is the latest stable Python release, and when was it released?", [WebSearchTool(), SAVE_FINDING], instructions, log)
    print(f"agent > {answer}")
    searches = [item for item in log if item.type == "web_search_call"]
    check(bool(searches), "Gemini ran Google Search")
    check(any(search.queries for search in searches), "search calls carry their queries")
    # Gemini reports sources with the answer that uses them: on the search call when the search and the
    # answer are one response, and otherwise as citations on the answer text
    citations = [
        annotation for item in log if item.type == "assistant_message"
        for part in item.content for annotation in part.annotations
    ]
    check(any(search.sources for search in searches) or bool(citations), f"answer cites its sources ({len(citations)} citations)")
    check(bool(FINDINGS), f"saved {len(FINDINGS)} finding(s) with the function tool")
    check("python" in answer.lower() or "3." in answer, "answered the question")


def scenario_code() -> None:
    history: list = []
    log: list = []
    code_execution = ProviderTool(provider="google", definition={"code_execution": {}})

    answer = run_turn(history, "Use code execution to compute the sum of the first 50 primes.", [code_execution], "Be brief.", log)
    print(f"agent > {answer}")
    check(any(item.type == "provider_output" and item.provider_type == "executable_code" for item in log), "Gemini wrote code")
    check(any(item.type == "provider_output" and item.provider_type == "code_execution_result" for item in log), "Gemini ran it")
    check("5117" in answer.replace(",", ""), "answered 5117")

    # the code execution parts are replayed in the next turn
    answer = run_turn(history, "Now divide that by 7 with code execution, rounded to 2 decimals.", [code_execution], "Be brief.", log)
    print(f"agent > {answer}")
    check("731" in answer, "follow-up used the earlier result (731.0)")


SCENARIOS = {"tools": scenario_tools, "stream": scenario_stream, "research": scenario_research, "code": scenario_code}


def chat() -> None:
    history: list = []
    print(f"Chatting with {MODEL}. Type 'q' to quit.")
    while True:
        user_text = input("\nyou > ").strip()
        if user_text.lower() in {"q", "quit", "exit"}:
            return
        if user_text:
            print(f"agent > {run_turn(history, user_text, [*WEATHER_TOOLS, WebSearchTool()], WEATHER_INSTRUCTIONS, [])}")


def main(argv: list[str]) -> int:
    if "--chat" in argv:
        chat()
        return 0

    names = argv or list(SCENARIOS)
    failed = []
    for name in names:
        print(f"\n=== {name} ({MODEL}) ===")
        try:
            SCENARIOS[name]()
        except Exception as exc:
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            failed.append(name)

    print(f"\n{len(names) - len(failed)}/{len(names)} scenarios passed" + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
