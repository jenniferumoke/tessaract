import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from .provider import Provider

if TYPE_CHECKING:
    from google.genai import Client


@dataclass
class GoogleProvider(Provider):
    '''Holds the Google Gen AI SDK client, for the Gemini Developer API or Gemini Enterprise (Vertex AI).

        api_key falls back to GOOGLE_API_KEY, then GEMINI_API_KEY. Gemini Enterprise authenticates with
        Google Cloud credentials instead: pass provider_args={"vertexai": True, "project": ..., "location": ...}
        and no API key is needed.

        The Gen AI SDK takes its HTTP settings as http_options, so the typed fields are translated:
        base_url and default_headers are sent as http_options base_url and headers, timeout (seconds) as
        http_options.timeout in milliseconds, and max_retries as http_options.retry_options.attempts,
        which counts the first request too. default_query is sent as query params on the HTTP client.
        An http_options in provider_args is merged in, its fields winning.
    '''

    def __post_init__(self) -> None:
        try:
            from google import genai
        except ModuleNotFoundError as exc:
            if exc.name not in {"google", "google.genai"}:
                raise
            raise ImportError(
                "Google support requires the optional dependency. "
                'Install it with: pip install "tessaract[google]"'
            ) from exc

        uses_vertex = bool(self.provider_args.get("vertexai") or self.provider_args.get("enterprise"))

        # Gemini Enterprise uses Google Cloud credentials, so an API key from the environment isn't picked up
        if self.api_key is None and not uses_vertex:
            self.api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")

        if self.api_key is None and not uses_vertex:
            raise ValueError(
                "No Google API key found. Pass api_key to GoogleProvider, set the GOOGLE_API_KEY or "
                "GEMINI_API_KEY environment variable, or pass provider_args={'vertexai': True, ...} "
                "to use Google Cloud credentials."
            )

        self._client = genai.Client(**self._client_kwargs())

    def _http_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {}

        if self.base_url is not None:
            options["base_url"] = self.base_url

        if self.default_headers is not None:
            options["headers"] = dict(self.default_headers)

        if self.timeout is not None:
            options["timeout"] = int(self.timeout * 1000)

        if self.max_retries is not None:
            if self.max_retries < 0:
                raise ValueError(f"max_retries must be 0 or more, got {self.max_retries}.")
            # attempts counts the first request; one attempt turns retries off
            options["retry_options"] = {"attempts": self.max_retries + 1}

        if self.default_query is not None:
            options["client_args"] = {"params": dict(self.default_query)}

        return options

    def _client_kwargs(self) -> dict:
        '''Keyword arguments for genai.Client: the typed fields that are set, overridden by provider_args.'''
        provider_args = dict(self.provider_args)
        http_options = self._http_options()

        native_http_options = provider_args.pop("http_options", None)
        if native_http_options is not None:
            if not isinstance(native_http_options, dict):
                native_http_options = native_http_options.model_dump(exclude_none=True)
            http_options = {**http_options, **native_http_options}

        typed_args: dict[str, Any] = {}

        # Gemini Enterprise with Google Cloud credentials takes no API key
        if self.api_key is not None:
            typed_args["api_key"] = self.api_key

        if http_options:
            typed_args["http_options"] = http_options

        return {**typed_args, **provider_args}

    @property
    def client(self) -> "Client":
        return cast("Client", self._client)
