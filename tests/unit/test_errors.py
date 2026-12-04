'''Provider SDK exceptions are raised as tessaract.APIError subclasses, the same on every provider.'''
import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import pytest

import tessaract
from tessaract import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    OverloadedError,
    PaymentRequiredError,
    RateLimitError,
    TessaractError,
    UnsupportedToolOptionError,
)
from tessaract.errors import retry_after_seconds, status_error_class


# --- the error types ------------------------------------------------------------

@pytest.mark.parametrize(("status", "error_class"), [
    (400, BadRequestError),
    (401, AuthenticationError),
    (402, PaymentRequiredError),
    (404, NotFoundError),
    (429, RateLimitError),
    (500, InternalServerError),
    (502, InternalServerError),
    (503, OverloadedError),
    (529, OverloadedError),
    (418, APIStatusError),
])
def test_status_error_class(status, error_class):
    assert status_error_class(status) is error_class


@pytest.mark.parametrize(("error", "retryable"), [
    (RateLimitError("", provider="openai", status_code=429), True),
    (InternalServerError("", provider="openai", status_code=500), True),
    (APIStatusError("", provider="openai", status_code=408), True),
    (BadRequestError("", provider="openai", status_code=400), False),
    (AuthenticationError("", provider="openai", status_code=401), False),
    (APIConnectionError("", provider="openai"), True),
    (APITimeoutError("", provider="openai"), True),
    (APIError("", provider="openai"), False),
])
def test_retryable(error, retryable):
    assert error.retryable is retryable


def test_every_error_is_a_tessaract_error():
    assert issubclass(APIError, TessaractError)
    # still a ValueError, so existing except ValueError clauses keep working
    assert issubclass(UnsupportedToolOptionError, TessaractError)
    assert issubclass(UnsupportedToolOptionError, ValueError)


def test_str_names_provider_status_and_code():
    error = RateLimitError("Slow down.", provider="anthropic", status_code=429, code="rate_limit_error")
    assert str(error) == "anthropic 429 (rate_limit_error): Slow down."
    assert error.message == "Slow down."


@pytest.mark.parametrize(("headers", "seconds"), [
    ({"retry-after": "7"}, 7.0),
    ({"retry-after": "1.5"}, 1.5),
    ({"retry-after-ms": "250", "retry-after": "9"}, 0.25),
    ({}, None),
    (None, None),
    ({"retry-after": "soon"}, None),
])
def test_retry_after_seconds(headers, seconds):
    assert retry_after_seconds(headers) == seconds


def test_retry_after_http_date():
    when = datetime.now(timezone.utc) + timedelta(seconds=30)
    seconds = retry_after_seconds({"retry-after": format_datetime(when, usegmt=True)})
    assert seconds is not None and 25 < seconds <= 30


# --- each adapter maps its SDK's exceptions ---------------------------------------

def _httpx2_response(status, headers=None):
    import httpx2

    return httpx2.Response(status, headers=headers or {}, request=httpx2.Request("POST", "https://api.example.com"))


def test_openai_status_error(openai_adapter):
    import openai

    body = {"message": "Rate limit reached.", "type": "requests", "code": "rate_limit_exceeded"}
    exc = openai.RateLimitError(
        "Error code: 429 - ...",
        response=_httpx2_response(429, {"x-request-id": "req_1", "retry-after": "3"}),
        body=body,
    )

    error = openai_adapter.map_error(exc)

    assert type(error) is RateLimitError
    assert error.provider == "openai"
    assert error.status_code == 429
    assert error.message == "Rate limit reached."
    assert error.code == "rate_limit_exceeded"
    assert error.request_id == "req_1"
    assert error.retry_after == 3.0
    assert error.body == body
    assert error.raw is exc


def test_openai_connection_errors(openai_adapter):
    import httpx2
    import openai

    request = httpx2.Request("POST", "https://api.openai.com")
    assert type(openai_adapter.map_error(openai.APITimeoutError(request))) is APITimeoutError
    assert type(openai_adapter.map_error(openai.APIConnectionError(request=request))) is APIConnectionError


def test_anthropic_status_error(anthropic_adapter):
    import anthropic

    body = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}, "request_id": "req_2"}
    exc = anthropic.APIStatusError(
        "Error code: 529 - ...", response=_httpx2_response(529, {"request-id": "req_2"}), body=body,
    )

    error = anthropic_adapter.map_error(exc)

    assert type(error) is OverloadedError
    assert error.provider == "anthropic"
    assert error.message == "Overloaded"
    assert error.code == "overloaded_error"
    assert error.request_id == "req_2"
    assert error.retryable


def test_anthropic_timeout(anthropic_adapter):
    import anthropic
    import httpx2

    exc = anthropic.APITimeoutError(httpx2.Request("POST", "https://api.anthropic.com"))
    assert type(anthropic_adapter.map_error(exc)) is APITimeoutError


def test_google_status_error(google_adapter):
    from google.genai import errors

    payload = {"error": {"code": 429, "message": "Quota exceeded.", "status": "RESOURCE_EXHAUSTED"}}
    exc = errors.ClientError(429, payload, response=_httpx2_response(429, {"retry-after": "12"}))

    error = google_adapter.map_error(exc)

    assert type(error) is RateLimitError
    assert error.provider == "google"
    assert error.message == "Quota exceeded."
    assert error.code == "RESOURCE_EXHAUSTED"
    assert error.retry_after == 12.0
    assert error.body == payload


def test_google_rejected_api_key_is_an_authentication_error(google_adapter):
    '''Gemini answers a bad or expired key with 400 INVALID_ARGUMENT and the reason API_KEY_INVALID.'''
    from google.genai import errors

    payload = {"error": {
        "code": 400, "message": "API key not valid. Please pass a valid API key.", "status": "INVALID_ARGUMENT",
        "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}],
    }}

    error = google_adapter.map_error(errors.ClientError(400, payload))

    assert type(error) is AuthenticationError
    assert error.status_code == 400
    assert isinstance(error, APIStatusError)


def test_google_connection_error(google_adapter):
    import httpx2

    assert type(google_adapter.map_error(httpx2.ConnectError("refused"))) is APIConnectionError
    assert type(google_adapter.map_error(httpx2.ReadTimeout("slow"))) is APITimeoutError


def _openrouter_error(status, body, headers=None):
    import httpx
    from openrouter import errors

    response = httpx.Response(
        status, headers=headers or {}, text=json.dumps(body), request=httpx.Request("POST", "https://openrouter.ai"),
    )
    return errors.OpenRouterDefaultError(body["error"]["message"], response)


def test_openrouter_status_error(openrouter_adapter):
    body = {"error": {"code": 402, "message": "Insufficient credits."}}
    exc = _openrouter_error(402, body, {"request-id": "req_3"})

    error = openrouter_adapter.map_error(exc)

    assert type(error) is PaymentRequiredError
    assert error.provider == "openrouter"
    assert error.message == "Insufficient credits."
    assert error.request_id == "req_3"
    assert error.body == body
    assert error.raw is exc


def test_openrouter_code_that_repeats_the_status_is_dropped(openrouter_adapter):
    from openrouter import errors
    from openrouter.errors.unauthorizedresponse_error import UnauthorizedResponseErrorData
    import httpx

    body = {"error": {"code": 401, "message": "API key expired."}}
    response = httpx.Response(401, text=json.dumps(body), request=httpx.Request("POST", "https://openrouter.ai"))
    exc = errors.UnauthorizedResponseError(UnauthorizedResponseErrorData.model_validate(body), response)

    error = openrouter_adapter.map_error(exc)

    assert type(error) is AuthenticationError
    assert error.code is None
    assert str(error) == "openrouter 401: API key expired."


def test_openrouter_connection_errors(openrouter_adapter):
    import httpx
    from openrouter import errors

    assert type(openrouter_adapter.map_error(errors.NoResponseError())) is APIConnectionError
    assert type(openrouter_adapter.map_error(httpx.ConnectError("refused"))) is APIConnectionError
    assert type(openrouter_adapter.map_error(httpx.ConnectTimeout("slow"))) is APITimeoutError


def test_unrelated_exceptions_are_not_mapped(openai_adapter, google_adapter):
    assert openai_adapter.map_error(ValueError("bad input")) is None
    assert google_adapter.map_error(KeyError("x")) is None


# --- the client raises them -------------------------------------------------------

def test_send_raises_the_canonical_error(client, fake_openai):
    import openai

    exc = openai.AuthenticationError("Error code: 401", response=_httpx2_response(401), body={"message": "Bad key."})
    fake_openai.responses.create.side_effect = exc

    with pytest.raises(AuthenticationError, match="Bad key.") as info:
        client.send(model="oai/gpt-test", input="hi")

    assert info.value.__cause__ is exc


def test_stream_raises_the_canonical_error(client, fake_openai):
    import openai

    exc = openai.RateLimitError("Error code: 429", response=_httpx2_response(429), body={"message": "Slow down."})
    fake_openai.responses.stream.side_effect = exc

    events = client.send(model="oai/gpt-test", input="hi", stream=True)
    with pytest.raises(RateLimitError):
        next(events)


def test_google_send_and_stream_raise_the_canonical_error(google_client, google_api):
    google_api.status_code = 404
    google_api.responses = [{"error": {"code": 404, "message": "Model not found.", "status": "NOT_FOUND"}}]

    with pytest.raises(NotFoundError, match="Model not found."):
        google_client.send(model="g/gemini-nope", input="hi")

    with pytest.raises(NotFoundError):
        list(google_client.send(model="g/gemini-nope", input="hi", stream=True))


def test_errors_from_tessaract_itself_pass_through(client):
    # input validation raises before any request, and isn't an APIError
    with pytest.raises(ValueError) as info:
        client.send(model="no-prefix", input="hi")
    assert not isinstance(info.value, APIError)


def test_public_names():
    for name in ("APIError", "RateLimitError", "AuthenticationError", "APIConnectionError", "TessaractError"):
        assert name in tessaract.__all__
