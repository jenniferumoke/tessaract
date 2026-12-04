'''Gemini REST payloads modeled on gemini-4-neon responses.'''

from typing import Any

MODEL = "gemini-4-neon"
SIGNATURE = "c2lnbmF0dXJl"
THOUGHT = {"text": "I need the weather tool.", "thought": True}
PARIS_CALL = {
    "functionCall": {"id": "call_1", "name": "get_weather", "args": {"city": "Paris"}},
    "thoughtSignature": SIGNATURE,
}
ROME_CALL = {"functionCall": {"id": "call_2", "name": "get_weather", "args": {"city": "Rome"}}}
ANSWER = "The latest stable release is Python 3.15."

GROUNDING = {
    "groundingChunks": [
        {"web": {"uri": "https://www.python.org/downloads/", "title": "Python downloads"}},
        {"web": {"uri": "https://docs.python.org/3/whatsnew/3.15.html", "title": "What's new"}},
    ],
    "groundingSupports": [
        {"groundingChunkIndices": [0, 1], "segment": {"endIndex": len(ANSWER), "text": ANSWER}},
    ],
    "webSearchQueries": ["latest stable Python release", "Python downloads"],
}

CODE_OUTPUT = f"{2**100}\n"
EXECUTABLE_CODE = {
    "executableCode": {"code": "print(2**100)", "language": "PYTHON", "id": "x"},
    "thoughtSignature": SIGNATURE,
}
CODE_RESULT = {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": CODE_OUTPUT, "id": "x"}}

ERROR = {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "Invalid request."}}


def search_parts(call_id: str, queries: list[str]) -> list[dict]:
    return [
        {
            "toolCall": {"id": call_id, "toolType": "GOOGLE_SEARCH_WEB", "args": {"queries": queries}},
            "thoughtSignature": SIGNATURE,
        },
        {
            "toolResponse": {
                "id": call_id, "toolType": "GOOGLE_SEARCH_WEB",
                "response": {"search_suggestions": "<div>Python downloads</div>"},
            },
            "thoughtSignature": SIGNATURE,
        },
    ]


def usage(**overrides) -> dict[str, Any]:
    return {
        "promptTokenCount": 89,
        "candidatesTokenCount": 19,
        "thoughtsTokenCount": 50,
        "totalTokenCount": 158,
        **overrides,
    }


def response(
    parts: list[dict],
    *,
    finish_reason: str | None = "STOP",
    grounding: dict | None = None,
    **overrides,
) -> dict[str, Any]:
    candidate = {"content": {"role": "model", "parts": parts}}
    if finish_reason is not None:
        candidate["finishReason"] = finish_reason
    if grounding is not None:
        candidate["groundingMetadata"] = grounding

    return {
        "candidates": [candidate],
        "usageMetadata": usage(),
        "modelVersion": MODEL,
        "responseId": "r1",
        **overrides,
    }
