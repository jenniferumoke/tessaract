'''Saving and loading conversation history.

    dump_history turns a history (the list you pass as input) into plain JSON data, and load_history
    turns that data back into a history you can keep sending:

        with open("chat.json", "w") as f:
            json.dump(dump_history(history), f)

        with open("chat.json") as f:
            history = load_history(json.load(f))

    Output items keep their provider-native payload in raw, so a loaded history replays losslessly:
    reasoning, encrypted content, thought signatures and IDs are kept. After loading, raw holds the
    native payload as a dict (or a list of dicts) in the shape the provider's API takes as input,
    rather than an SDK object. As before, replay a history only to the provider that produced it.
'''

import base64
import json
from collections.abc import Sequence
from typing import Any, cast

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from .types.input_types import (
    ComputerToolResult,
    FunctionToolResult,
    InputType,
    ProviderToolResult,
    ShellToolResult,
    SystemPrompt,
    UserMessage,
)
from .types.output_types import (
    AssistantMessage,
    ComputerCallOutputItem,
    FunctionCallOutputItem,
    OutputItem,
    ProviderOutputItem,
    ReasoningOutputItem,
    ShellCallOutputItem,
    TextOutputItem,
    WebSearchCallOutputItem,
)

HistoryItem = str | InputType | AssistantMessage | OutputItem

_BY_TYPE: dict[str, type[BaseModel]] = {
    model.model_fields["type"].default: model
    for model in (
        FunctionToolResult,
        ComputerToolResult,
        ShellToolResult,
        ProviderToolResult,
        AssistantMessage,
        ReasoningOutputItem,
        FunctionCallOutputItem,
        WebSearchCallOutputItem,
        ComputerCallOutputItem,
        ShellCallOutputItem,
        TextOutputItem,
        ProviderOutputItem,
    )
}
_BY_ROLE: dict[str, type[BaseModel]] = {"user": UserMessage, "system": SystemPrompt}


def _is_tessaract_model(value: Any) -> bool:
    return isinstance(value, BaseModel) and type(value).__module__.startswith("tessaract.")


def _dump_native(value: Any) -> Any:
    '''A provider payload as JSON data, in the shape the provider's API takes as input.'''
    if isinstance(value, list | tuple):
        return [_dump_native(item) for item in value]

    if isinstance(value, dict):
        return {key: _dump_native(item) for key, item in value.items()}

    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")

    if _is_tessaract_model(value):
        return _dump_model(value)

    # an item the OpenRouter SDK didn't recognize keeps its payload in .raw
    if getattr(value, "is_unknown", False) and isinstance(getattr(value, "raw", None), dict):
        return _dump_native(value.raw)

    if isinstance(value, BaseModel):
        if type(value).__module__.startswith("google.genai"):
            # the Gen AI SDK accepts snake_case field names, and the Google adapter reads them
            return value.model_dump(mode="json", exclude_none=True, warnings=False)

        # as the OpenAI and Anthropic SDKs send a model in a request body: wire names (e.g. "async" for
        # async_), only the fields the API returned, and none of the SDK's own fields (__api_exclude__,
        # e.g. the parsed_arguments of a streamed function call)
        return value.model_dump(
            mode="json",
            by_alias=True,
            exclude_unset=True,
            exclude=getattr(value, "__api_exclude__", None),
            warnings=False,
        )

    return to_jsonable_python(value, bytes_mode="base64", fallback=str)


def _dump_model(item: BaseModel) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for name in type(item).model_fields:
        value = getattr(item, name)
        if name == "raw":
            data[name] = _dump_native(value)
        elif _is_tessaract_model(value) or (isinstance(value, list) and any(_is_tessaract_model(v) for v in value)):
            data[name] = _dump_native(value)
        else:
            data[name] = to_jsonable_python(value, bytes_mode="base64", fallback=str)
    return data


def dump_history(history: Sequence[HistoryItem] | str) -> list[Any]:
    '''A conversation history as JSON-serializable data: pass the result to json.dump.

        Every item is kept: messages, tool results, and output items with their native raw payloads.
        Bytes, such as a ComputerToolResult's screenshot, are base64-encoded.
    '''
    if isinstance(history, str):
        return [history]

    data: list[Any] = []
    for item in history:
        if isinstance(item, str):
            data.append(item)
        elif isinstance(item, BaseModel) and _is_tessaract_model(item):
            data.append(_dump_model(item))
        else:
            raise TypeError(
                f"Can't save {type(item).__name__} in a history. A history holds strings, input items "
                "and output items from responses."
            )
    return data


def load_history(data: Sequence[Any]) -> list[HistoryItem]:
    '''Rebuilds a history saved with dump_history. Pass the result to send as input.'''
    if isinstance(data, str | bytes) or not isinstance(data, Sequence):
        raise TypeError("load_history takes the list dump_history returned, e.g. json.load(f).")

    history: list[HistoryItem] = []
    for index, entry in enumerate(data):
        if isinstance(entry, str):
            history.append(entry)
            continue

        if not isinstance(entry, dict):
            raise ValueError(f"History item {index} is a {type(entry).__name__}, not a saved item.")

        model = _BY_TYPE.get(entry.get("type", "")) or _BY_ROLE.get(entry.get("role", ""))
        if model is None:
            raise ValueError(f"History item {index} has an unknown type: {entry.get('type') or entry.get('role')!r}.")

        # validating from JSON decodes base64 bytes fields, such as a ComputerToolResult's screenshot
        history.append(cast(HistoryItem, model.model_validate_json(json.dumps(entry))))
    return history
