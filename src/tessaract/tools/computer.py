from typing import Any, Literal

from pydantic import BaseModel, Field


class ComputerUseTool(BaseModel):
    '''Lets the model control a computer: your code runs each action and returns a screenshot.

        Maps to OpenAI's computer tool and Anthropic's computer_toolset_20260801. Calls come back as
        ComputerCallOutputItems; answer each one with a ComputerToolResult.

        cache: add a cache breakpoint to the tool definition. Anthropic only; OpenAI caches automatically.
        provider_options: native tool fields, e.g. {"configs": {"zoom": {"enabled": False}}} for Anthropic.

        Anthropic's earlier computer_20251124 tool has a different call shape; use a ProviderTool for it.

        OpenRouter has no native equivalent, so sending this tool to it raises UnsupportedToolOptionError.

        A history with computer use calls can move to another provider: each call and its ComputerToolResult
        are sent as that provider's own computer call when the request offers this tool and the provider can
        express the actions (an OpenAI batch becomes one Anthropic call per action), and otherwise as a call to
        a function named "computer" with the canonical actions, screenshot included (always on Gemini and
        OpenRouter). Coordinates aren't scaled. See Tessaract.send.
    '''
    type: Literal["computer"] = "computer"
    cache: bool = False
    provider_options: dict[str, Any] = Field(default_factory=dict)
