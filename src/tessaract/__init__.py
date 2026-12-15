from importlib.metadata import PackageNotFoundError, version as _package_version

from .adapters.anthropic.anthropic_adapter import DEFAULT_ANTHROPIC_MAX_TOKENS
from .client import Tessaract
from .providers.anthropic_provider import AnthropicProvider
from .providers.google_provider import GoogleProvider
from .providers.openai_provider import OpenAIProvider
from .providers.openrouter_provider import OpenRouterProvider
from .errors import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    ConflictError,
    InternalServerError,
    NotFoundError,
    OverloadedError,
    PaymentRequiredError,
    PermissionDeniedError,
    RateLimitError,
    RequestTooLargeError,
    TessaractError,
    UnprocessableEntityError,
    UnsupportedToolOptionError,
    HistoryConversionError,
    HistoryConversionWarning,
)
from .history import dump_history, load_history
from .tools import (
    ComputerUseTool,
    ContainerEnvironment,
    FunctionTool,
    InputSchema,
    Property,
    ProviderTool,
    ShellTool,
    Tool,
    UserLocation,
    WebSearchTool,
)
from .types.input_types import (
    ComputerToolResult,
    FunctionToolResult,
    ProviderToolResult,
    ShellCommandOutput,
    ShellToolResult,
    SystemPrompt,
    UserMessage,
)
from .types.request import CacheOptions, ReasoningOptions

__all__ = [
    "APIConnectionError",
    "APIError",
    "APIStatusError",
    "APITimeoutError",
    "AnthropicProvider",
    "AuthenticationError",
    "BadRequestError",
    "CacheOptions",
    "ComputerToolResult",
    "ComputerUseTool",
    "ConflictError",
    "ContainerEnvironment",
    "DEFAULT_ANTHROPIC_MAX_TOKENS",
    "FunctionTool",
    "FunctionToolResult",
    "GoogleProvider",
    "InputSchema",
    "InternalServerError",
    "NotFoundError",
    "OpenAIProvider",
    "OpenRouterProvider",
    "OverloadedError",
    "PaymentRequiredError",
    "PermissionDeniedError",
    "Property",
    "ProviderTool",
    "ProviderToolResult",
    "RateLimitError",
    "ReasoningOptions",
    "RequestTooLargeError",
    "ShellCommandOutput",
    "ShellTool",
    "ShellToolResult",
    "SystemPrompt",
    "Tessaract",
    "TessaractError",
    "Tool",
    "UnprocessableEntityError",
    "UnsupportedToolOptionError",
    "HistoryConversionError",
    "HistoryConversionWarning",
    "UserLocation",
    "UserMessage",
    "WebSearchTool",
    "__version__",
    "dump_history",
    "load_history",
]

try:
    __version__ = _package_version("tessaract")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"

