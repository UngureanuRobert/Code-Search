"""Issues and pull requests, read from the GitHub API.

Only public data is read, so no token is needed. Without one GitHub allows 60
requests an hour, and each request returns up to 100 items: enough to read a
few thousand issues in one go and to stay up to date afterwards.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime
from typing import Any

_PER_PAGE = 100
_API = "https://api.github.com"
_REMOTE = re.compile(r"github\.com[:/]([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")
_NEXT = re.compile(r'<([^>]+)>;\s*rel="next"')
_MAX_BODY = 4000

Page = tuple[list[dict[str, Any]], str | None]
"""The items of one response, and the address of the next page if there is one."""
Get = Callable[[str, Mapping[str, str]], Page]


class GitHubError(RuntimeError):
    """The GitHub API could not be read."""


class RateLimitError(GitHubError):
    """GitHub refuses further requests until ``retry_at``."""

    def __init__(self, retry_at: datetime | None) -> None:
        when = f" until {retry_at:%H:%M} UTC" if retry_at else ""
        super().__init__(f"GitHub's request limit is used up{when}")
        self.retry_at = retry_at


def repository_of(remote_url: str | None) -> tuple[str, str] | None:
    """(owner, name) if a git remote points at GitHub, over HTTPS or SSH."""
    match = _REMOTE.search(remote_url or "")
    return (match.group(1), match.group(2)) if match else None


def http_get(url: str, headers: Mapping[str, str]) -> Page:
    request = urllib.request.Request(url, headers=dict(headers))
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            link = _NEXT.search(reply.headers.get("Link") or "")
            return json.load(reply), link.group(1) if link else None
    except urllib.error.HTTPError as error:
        if error.code in (403, 429) and error.headers.get("X-RateLimit-Remaining") == "0":
            reset = error.headers.get("X-RateLimit-Reset")
            raise RateLimitError(
                datetime.fromtimestamp(int(reset), UTC) if reset else None
            ) from None
        raise GitHubError(f"GitHub answered HTTP {error.code}") from None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise GitHubError(f"could not read from GitHub: {error}") from None


def issue_pages(
    owner: str,
    name: str,
    *,
    since: datetime | None = None,
    token: str | None = None,
    get: Get = http_get,
) -> Iterator[list[dict[str, Any]]]:
    """Issues and pull requests of a repository, one page at a time.

    They come in the order they were last updated, oldest update first, and
    with ``since`` only those updated at or after that moment. Reading can
    therefore stop anywhere and continue from the latest update already seen.
    """
    url: str | None = (
        f"{_API}/repos/{owner}/{name}/issues"
        f"?state=all&sort=updated&direction=asc&per_page={_PER_PAGE}"
    )
    if since is not None:
        url = f"{url}&since={since.astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}"
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "codesearch",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    while url is not None:
        items, url = get(url, headers)
        if items:
            yield [_row(item) for item in items]


def _row(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "number": int(item["number"]),
        # The API lists pull requests among the issues and marks them with this key.
        "is_pull_request": "pull_request" in item,
        "title": _text(item.get("title")),
        "body": _text(item.get("body"))[:_MAX_BODY],
        "state": _text(item.get("state")),
        "created_at": datetime.fromisoformat(item["created_at"]),
        "updated_at": datetime.fromisoformat(item["updated_at"]),
        "closed_at": datetime.fromisoformat(item["closed_at"]) if item.get("closed_at") else None,
        "url": _text(item.get("html_url")),
    }


def _text(value: object) -> str:
    # PostgreSQL text cannot hold a NUL character.
    return str(value or "").replace("\x00", "")
