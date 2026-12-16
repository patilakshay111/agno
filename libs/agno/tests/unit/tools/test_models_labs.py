"""Unit tests for ModelsLabTools class."""

from unittest.mock import MagicMock, patch

import pytest
from requests.exceptions import RequestException

from agno.models.response import FileType
from agno.tools.models_labs import ModelsLabTools


@pytest.fixture
def mock_requests_post():
    """Mock requests.post to return a canned generation response."""
    with patch("agno.tools.models_labs.requests.post") as mock_post:
        mock_post.return_value.json.return_value = {"status": "success", "eta": 10}
        yield mock_post


def test_generate_media_passes_default_timeout(mock_requests_post):
    """Test that the generation request receives the default HTTP timeout."""
    tools = ModelsLabTools(api_key="test-key")
    tools.generate_media("a sunset over the ocean")

    assert mock_requests_post.call_args[1]["timeout"] == 120


def test_generate_media_passes_configured_timeout(mock_requests_post):
    """Test that the generation request receives the configured HTTP timeout."""
    tools = ModelsLabTools(api_key="test-key", timeout=12)
    tools.generate_media("a sunset over the ocean")

    assert mock_requests_post.call_args[1]["timeout"] == 12


def test_wait_for_media_passes_configured_timeout(mock_requests_post):
    """Test that the fetch request receives the configured HTTP timeout."""
    tools = ModelsLabTools(api_key="test-key", timeout=12)
    tools._wait_for_media("media-id-123", eta=1)

    assert mock_requests_post.call_args[1]["timeout"] == 12


def test_wait_for_media_stops_at_max_wait_time(mock_requests_post):
    """Test that polling gives up once max_wait_time has passed."""
    mock_requests_post.side_effect = RequestException("Read timed out")

    tools = ModelsLabTools(api_key="test-key", max_wait_time=10)
    with patch("agno.tools.models_labs.time.monotonic", side_effect=[0, 0, 1000]):
        success = tools._wait_for_media("media-id-123", eta=1)

    assert success is False
    mock_requests_post.assert_called_once()


def _mock_response(payload):
    response = MagicMock()
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    response.status_code = 200
    return response


@pytest.mark.parametrize(
    "file_type,route",
    [(FileType.MP4, "video"), (FileType.PNG, "images")],
)
@pytest.mark.parametrize("wait", [False, True])
def test_generate_media_polls_provider_request_id(file_type, route, wait):
    """Regression test: status polling must use the provider request ID, not the local UUID."""
    tool = ModelsLabTools(api_key="offline", file_type=file_type, wait_for_completion=wait, max_wait_time=2)
    expected = f"https://modelslab.com/api/v6/{route}/fetch/731205"
    link = f"https://example.org/artifact.{file_type.value.lower()}"
    polls = []

    generation = {"status": "processing", "id": 731205, "eta": 5, "future_links": [link], "fetch_result": expected}
    fetch_ok = {"status": "success", "id": 731205, "output": [link]}

    def _side_effect(url, *args, **kwargs):
        if url == tool.url:
            return _mock_response(generation)
        polls.append(url)
        return _mock_response(fetch_ok)

    with patch("agno.tools.models_labs.requests.post", side_effect=_side_effect):
        result = tool.generate_media("offline test")

    artifact = (result.videos or result.images)[0]
    # Local UUID stays on the artifact; polling must use the provider ID.
    assert artifact.id != "731205"
    assert polls == ([expected] if wait else [])


def test_generate_media_skips_polling_without_request_id():
    """Without a provider request ID there is nothing valid to poll."""
    tool = ModelsLabTools(api_key="offline", file_type=FileType.MP4, wait_for_completion=True, max_wait_time=2)
    link = "https://example.org/artifact.mp4"
    generation = {"status": "processing", "eta": 5, "future_links": [link]}
    polls = []

    def _side_effect(url, *args, **kwargs):
        if url == tool.url:
            return _mock_response(generation)
        polls.append(url)
        return _mock_response({"status": "success"})

    with patch("agno.tools.models_labs.requests.post", side_effect=_side_effect):
        result = tool.generate_media("offline test")

    assert polls == []
    assert result.videos is not None and len(result.videos) == 1
