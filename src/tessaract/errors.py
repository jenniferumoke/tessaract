'''Errors Tessaract raises.

    A failed provider request raises an APIError subclass, whatever the provider: catch
    tessaract.RateLimitError once instead of openai.RateLimitError, anthropic.RateLimitError,
    google.genai.errors.ClientError and openrouter.errors.TooManyRequestsResponseError.
    The provider SDK's exception is kept in raw and as __cause__.
'''

from collections.abc import Mapping
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from typing import Any


class TessaractError(Exception):
    '''Base class for every error Tessaract raises.'''


class UnsupportedToolOptionError(TessaractError, ValueError):
    '''A canonical tool option has no equivalent on the target provider.

        Tessaract raises instead of silently dropping the option, so the request never runs
        with settings the caller didn't get.
    '''


class HistoryConversionWarning(UserWarning):
    '''History items from another provider were converted before being sent.

        Messages, function calls, and the shell and computer use calls your code ran (a local ShellTool, a
        ComputerUseTool) are sent in a portable form, and counted by type, e.g. "2 shell_call" or
        "3 computer_call"; reasoning, server tool calls (including shell calls the
        provider ran in its container) and other provider-only items are left out, since no other provider
        can read them. To refuse the
        conversion instead, turn the warning into an error:

            warnings.simplefilter("error", tessaract.HistoryConversionWarning)

        To hide it: warnings.simplefilter("ignore", tessaract.HistoryConversionWarning).
    '''


class HistoryConversionError(TessaractError, ValueError):
    '''A call from another provider, answered by your code, has no portable form.

        Every call type Tessaract has today converts: function calls, and the shell and computer use calls
        your code ran, are rebuilt for the new provider (see Tessaract.send). The error is kept for call
        types added later that can't be.
    '''


class APIError(TessaractError):
    '''A request to a provider failed.

        message: the provider's error message
        provider: "openai", "anthropic", "google" or "openrouter"
        status_code: the HTTP status, or None when no response came back
        code: the provider's own error code or type, e.g. "rate_limit_error" (Anthropic),
            "context_length_exceeded" (OpenAI) or "RESOURCE_EXHAUSTED" (Google)
        request_id: the provider's request ID, for support requests
        retry_after: seconds the provider asked you to wait before retrying, from Retry-After
        body: the error response body, decoded from JSON when possible
        raw: the provider SDK's exception
    '''

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        code: str | None = None,
        request_id: str | None = None,
        retry_after: float | None = None,
        body: Any = None,
        raw: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.status_code = status_code
        self.code = code
        self.request_id = request_id
        self.retry_after = retry_after
        self.body = body
        self.raw = raw

    @property
    def retryable(self) -> bool:
        '''True when retrying the same request may succeed: connection errors, timeouts, 408, 409, 429 and 5xx.'''
        return self.status_code is not None and (self.status_code in {408, 409, 429} or self.status_code >= 500)

    def __str__(self) -> str:
        status = f" {self.status_code}" if self.status_code is not None else ""
        code = f" ({self.code})" if self.code else ""
        return f"{self.provider}{status}{code}: {self.message}"

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(message={self.message!r}, provider={self.provider!r}, "
            f"status_code={self.status_code!r}, code={self.code!r})"
        )


class APIConnectionError(APIError):
    '''No response came back: the connection failed or was dropped.'''

    @property
    def retryable(self) -> bool:
        return True


class APITimeoutError(APIConnectionError):
    '''The request timed out before a response came back.'''


class APIStatusError(APIError):
    '''The provider answered with an error status. Subclasses name the common statuses.'''
    status_code: int


class BadRequestError(APIStatusError):
    '''400: the request is invalid, e.g. an unknown parameter or a malformed history.'''


class AuthenticationError(APIStatusError):
    '''401, or a rejected API key: the key is missing, invalid or expired.'''


class PaymentRequiredError(APIStatusError):
    '''402: the account has no credits left (OpenRouter).'''


class PermissionDeniedError(APIStatusError):
    '''403: the key can't use this model or resource.'''


class NotFoundError(APIStatusError):
    '''404: the model or resource doesn't exist.'''


class ConflictError(APIStatusError):
    '''409: the request conflicts with the current state of a resource.'''


class RequestTooLargeError(APIStatusError):
    '''413: the request body is too large.'''


class UnprocessableEntityError(APIStatusError):
    '''422: the request is well formed but can't be processed.'''


class RateLimitError(APIStatusError):
    '''429: too many requests, or a quota is exhausted. retry_after says how long to wait, when known.'''


class InternalServerError(APIStatusError):
    '''5xx: the provider failed.'''


class OverloadedError(InternalServerError):
    '''529, or 503: the provider or the upstream model is overloaded.'''


_STATUS_ERRORS: dict[int, type[APIStatusError]] = {
    400: BadRequestError,
    401: AuthenticationError,
    402: PaymentRequiredError,
    403: PermissionDeniedError,
    404: NotFoundError,
    409: ConflictError,
    413: RequestTooLargeError,
    422: UnprocessableEntityError,
    429: RateLimitError,
    503: OverloadedError,
    529: OverloadedError,
}


def status_error_class(status_code: int) -> type[APIStatusError]:
    '''The APIStatusError subclass for an HTTP status.'''
    if status_code in _STATUS_ERRORS:
        return _STATUS_ERRORS[status_code]
    if status_code >= 500:
        return InternalServerError
    return APIStatusError


def retry_after_seconds(headers: Mapping[str, str] | None) -> float | None:
    '''Reads retry-after-ms or Retry-After (seconds or an HTTP date) from response headers.'''
    if not headers:
        return None

    try:
        if (ms := headers.get("retry-after-ms")) is not None:
            return float(ms) / 1000
    except (TypeError, ValueError):
        pass

    value = headers.get("retry-after")
    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        pass

    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
