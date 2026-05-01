"""Async HTTP client for the CBP CROSS API.

Notes:
- No auth, no documented rate limits, but Akamai is in front so we add jitter.
- A bootstrap GET to '/' picks up any IIS session cookies before bulk fetching.
"""
from __future__ import annotations

import asyncio
import random
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

BASE_URL = "https://rulings.cbp.gov"
SEARCH_PATH = "/api/search"
RULING_PATH = "/api/ruling/{ruling_number}"
USER_AGENT = "adalat-ai-research/0.1 (sai@adalat.ai)"

JITTER_MIN = 0.05
JITTER_MAX = 0.15


class RetryableHTTPError(Exception):
    """Raised when a response should trigger tenacity backoff."""


async def make_client() -> httpx.AsyncClient:
    """Build an AsyncClient and warm it with a homepage GET to grab any cookies."""
    client = httpx.AsyncClient(
        base_url=BASE_URL,
        http2=True,
        timeout=httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0),
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        follow_redirects=True,
    )
    try:
        await client.get("/")
    except Exception:
        pass
    return client


async def _jittered_sleep() -> None:
    await asyncio.sleep(random.uniform(JITTER_MIN, JITTER_MAX))


async def _request_with_retry(client: httpx.AsyncClient, method: str, url: str, **kwargs: Any) -> httpx.Response:
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        retry=retry_if_exception_type((RetryableHTTPError, httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)),
        reraise=True,
    ):
        with attempt:
            await _jittered_sleep()
            resp = await client.request(method, url, **kwargs)
            if resp.status_code in (429, 502, 503, 504):
                raise RetryableHTTPError(f"{resp.status_code} for {url}")
            return resp
    raise RuntimeError("unreachable")


async def fetch_search_page(client: httpx.AsyncClient, term: str, page: int, page_size: int = 500,
                            collection: str = "ALL", commodity_grouping: str = "ALL",
                            sort_by: str = "DATE_DESC") -> dict[str, Any]:
    """Fetch one search results page. Returns parsed JSON dict."""
    params = {
        "term": term,
        "collection": collection,
        "commodityGrouping": commodity_grouping,
        "sortBy": sort_by,
        "pageSize": page_size,
        "page": page,
    }
    resp = await _request_with_retry(client, "GET", SEARCH_PATH, params=params)
    resp.raise_for_status()
    return _safe_json(resp)


async def fetch_ruling(client: httpx.AsyncClient, ruling_number: str) -> tuple[int, dict[str, Any] | None, bytes | None]:
    """Fetch a single ruling's detail JSON.

    Returns:
        (status_code, parsed_json_or_None, raw_bytes_if_unparseable)
        - 200 + parsed dict if success
        - 404 + None if not found
        - status + None + raw bytes if JSON parse failed (caller should dump for review)
    """
    url = RULING_PATH.format(ruling_number=ruling_number)
    resp = await _request_with_retry(client, "GET", url)
    if resp.status_code == 404:
        return 404, None, None
    resp.raise_for_status()
    try:
        return 200, _safe_json(resp), None
    except Exception:
        return resp.status_code, None, resp.content


def _safe_json(resp: httpx.Response) -> dict[str, Any]:
    """Parse JSON, falling back to windows-1252 if UTF-8 fails (older OCR'd rulings)."""
    try:
        return resp.json()
    except Exception:
        import json
        text = resp.content.decode("windows-1252", errors="replace")
        return json.loads(text)
