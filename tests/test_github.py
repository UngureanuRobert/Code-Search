"""The GitHub client, against prepared pages and against a real HTTP server on this machine."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

import pytest

from codesearch import github


def item(number: int, **extra: Any) -> dict[str, Any]:
    return {
        "number": number,
        "title": f"Title {number}",
        "body": None,
        "state": "closed",
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": "2024-01-02T00:00:00Z",
        "closed_at": None,
        "html_url": f"https://github.com/acme/demo/issues/{number}",
        **extra,
    }


def test_issue_pages_follow_the_next_link_and_mark_pull_requests() -> None:
    calls: list[tuple[str, dict[str, str]]] = []

    def get(url: str, headers: Mapping[str, str]) -> github.Page:
        calls.append((url, dict(headers)))
        if len(calls) == 1:
            return [item(1), item(2, pull_request={})], "https://api.github.com/next-page"
        return [item(3, closed_at="2024-01-03T00:00:00Z")], None

    since = datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC)
    pages = list(github.issue_pages("acme", "demo", since=since, token="t0ken", get=get))

    assert [[row["number"] for row in page] for page in pages] == [[1, 2], [3]]
    assert [row["is_pull_request"] for row in pages[0]] == [False, True]
    assert pages[0][0]["body"] == ""
    assert pages[0][0]["updated_at"] == datetime(2024, 1, 2, tzinfo=UTC)
    assert pages[1][0]["closed_at"] == datetime(2024, 1, 3, tzinfo=UTC)
    first_url, first_headers = calls[0]
    assert first_url.startswith("https://api.github.com/repos/acme/demo/issues?")
    assert "sort=updated&direction=asc" in first_url
    assert first_url.endswith("&since=2024-01-02T03:04:05Z")
    assert first_headers["Authorization"] == "Bearer t0ken"
    assert calls[1][0] == "https://api.github.com/next-page"


def test_no_token_means_no_authorization_header() -> None:
    seen: list[Mapping[str, str]] = []

    def get(url: str, headers: Mapping[str, str]) -> github.Page:
        seen.append(headers)
        return [], None

    assert list(github.issue_pages("acme", "demo", get=get)) == []
    assert "Authorization" not in seen[0]


def test_text_that_postgresql_cannot_store_or_that_is_too_long_is_cleaned() -> None:
    def get(url: str, headers: Mapping[str, str]) -> github.Page:
        return [item(1, title="nul\x00byte", body="x" * 10_000)], None

    ((row,),) = github.issue_pages("acme", "demo", get=get)

    assert row["title"] == "nulbyte"
    assert len(row["body"]) == 4000


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/encode/httpx.git", ("encode", "httpx")),
        ("https://github.com/encode/httpx", ("encode", "httpx")),
        ("https://github.com/encode/httpx/", ("encode", "httpx")),
        ("git@github.com:encode/httpx.git", ("encode", "httpx")),
        ("ssh://git@github.com/python-trio/trio.git", ("python-trio", "trio")),
        ("https://github.com/psf/requests.github.io.git", ("psf", "requests.github.io")),
        ("https://gitlab.com/encode/httpx.git", None),
        ("/srv/git/httpx.git", None),
        (None, None),
    ],
)
def test_a_github_remote_is_recognized(url: str | None, expected: tuple[str, str] | None) -> None:
    assert github.repository_of(url) == expected


# --- against a real HTTP server -------------------------------------------------------

RESET = 1_790_000_000


class FakeGitHub(BaseHTTPRequestHandler):
    """Answers like api.github.com does for the cases the client has to tell apart."""

    seen: ClassVar[list[tuple[str, dict[str, str]]]] = []

    def do_GET(self) -> None:
        type(self).seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
        route = self.path.split("?")[0]
        base = f"http://{self.headers['Host']}"
        if route == "/repos/acme/demo/issues":
            link = f'<{base}/page2?cursor=abc>; rel="next", <{base}/first>; rel="first"'
            self.reply(200, [item(1), item(2, pull_request={})], {"Link": link})
        elif route == "/page2":
            self.reply(200, [item(3)], {})
        elif route == "/repos/acme/limited/issues":
            limits = {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(RESET)}
            self.reply(403, {"message": "API rate limit exceeded"}, limits)
        elif route == "/repos/acme/forbidden/issues":
            self.reply(403, {"message": "Resource not accessible"}, {"X-RateLimit-Remaining": "41"})
        elif route == "/repos/acme/broken/issues":
            self.reply(200, None, {}, raw=b"<html>not json</html>")
        else:
            self.reply(404, {"message": "Not Found"}, {})

    def reply(self, status: int, body: object, headers: dict[str, str], raw: bytes = b"") -> None:
        payload = raw or json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # keep test output quiet
        pass


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A local stand-in for api.github.com; the client is pointed at it."""
    FakeGitHub.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGitHub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(github, "_API", base)
    try:
        yield base
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_pages_are_fetched_over_http_by_following_the_link_header(api: str) -> None:
    pages = list(github.issue_pages("acme", "demo", token="t0ken"))

    assert [[row["number"] for row in page] for page in pages] == [[1, 2], [3]]
    (first_path, first_headers), (second_path, _) = FakeGitHub.seen
    assert first_path.startswith("/repos/acme/demo/issues?state=all&sort=updated&direction=asc")
    assert second_path == "/page2?cursor=abc"  # the address GitHub gave, not one built here
    assert first_headers["authorization"] == "Bearer t0ken"
    assert first_headers["user-agent"] == "codesearch"
    assert first_headers["accept"] == "application/vnd.github+json"


def test_a_used_up_request_limit_says_when_to_come_back(api: str) -> None:
    with pytest.raises(github.RateLimitError) as caught:
        list(github.issue_pages("acme", "limited"))

    assert caught.value.retry_at == datetime.fromtimestamp(RESET, UTC)
    assert "request limit is used up until" in str(caught.value)


@pytest.mark.parametrize(
    ("repository", "message"),
    [
        ("forbidden", "HTTP 403"),  # refused, but not because of the request limit
        ("missing", "HTTP 404"),
        ("broken", "could not read from GitHub"),
    ],
)
def test_other_failures_are_reported_as_plain_errors(
    api: str, repository: str, message: str
) -> None:
    with pytest.raises(github.GitHubError, match=message) as caught:
        list(github.issue_pages("acme", repository))

    assert not isinstance(caught.value, github.RateLimitError)


def test_an_unreachable_server_is_an_error_not_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as probe:  # a port nothing listens on
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setattr(github, "_API", f"http://127.0.0.1:{port}")

    with pytest.raises(github.GitHubError, match="could not read from GitHub"):
        list(github.issue_pages("acme", "demo"))
