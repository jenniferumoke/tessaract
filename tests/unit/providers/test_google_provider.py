import pytest

pytest.importorskip("google.genai")

from google.auth.credentials import AnonymousCredentials
from google.genai import types

from tessaract import GoogleProvider


@pytest.fixture(autouse=True)
def _clear_google_environment(monkeypatch):
    for name in (
        "GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_USE_ENTERPRISE", "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION",
    ):
        monkeypatch.delenv(name, raising=False)


def test_google_api_key_takes_precedence_over_gemini_api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")

    provider = GoogleProvider()
    with provider.client:
        assert provider._client_kwargs() == {"api_key": "google-key"}


def test_gemini_api_key_is_used_as_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")

    provider = GoogleProvider()
    with provider.client:
        assert provider._client_kwargs() == {"api_key": "gemini-key"}


def test_missing_api_key_raises():
    with pytest.raises(ValueError, match="GOOGLE_API_KEY or GEMINI_API_KEY"):
        GoogleProvider()


@pytest.mark.parametrize("use_env_key", [False, True], ids=["without_env_key", "with_env_key"])
def test_vertexai_uses_cloud_credentials_without_an_api_key(monkeypatch, use_env_key):
    if use_env_key:
        monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
    vertex_options = {
        "vertexai": True,
        "project": "test-project",
        "location": "us-central1",
        "credentials": AnonymousCredentials(),
    }

    provider = GoogleProvider(provider_args=vertex_options)
    with provider.client:
        assert provider.client.vertexai
        assert provider.api_key is None
        assert provider._client_kwargs() == vertex_options


def test_typed_fields_are_translated_to_sdk_http_options():
    provider = GoogleProvider(
        api_key="key", base_url="https://proxy.example", default_headers={"X-Custom": "1"},
        timeout=2.5, max_retries=2, default_query={"trace": "on"},
    )

    with provider.client:
        assert provider._client_kwargs() == {
            "api_key": "key",
            "http_options": {
                "base_url": "https://proxy.example",
                "headers": {"X-Custom": "1"},
                "timeout": 2500,
                "retry_options": {"attempts": 3},
                "client_args": {"params": {"trace": "on"}},
            },
        }


@pytest.mark.parametrize(
    "native_options",
    [
        {"timeout": 4000, "api_version": "v1beta"},
        types.HttpOptions(timeout=4000, api_version="v1beta"),
    ],
    ids=["dictionary", "sdk_model"],
)
def test_native_http_options_merge_and_override_typed_fields(native_options):
    provider = GoogleProvider(
        api_key="key", timeout=1.5, max_retries=0, default_headers={"X-Custom": "1"},
        provider_args={"http_options": native_options},
    )

    with provider.client:
        assert provider._client_kwargs() == {
            "api_key": "key",
            "http_options": {
                "timeout": 4000,
                "api_version": "v1beta",
                "headers": {"X-Custom": "1"},
                "retry_options": {"attempts": 1},
            },
        }


def test_negative_max_retries_raises():
    with pytest.raises(ValueError, match="max_retries must be 0 or more"):
        GoogleProvider(api_key="key", max_retries=-1)
