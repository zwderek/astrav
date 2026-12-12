"""HTTP/TAP implementation of ``ArchiveClient`` using ``httpx``."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from astrav.core.schemas import FetchStatus


class RetryableArchiveError(RuntimeError):
    """Raised on transient HTTP 429/5xx archive errors with optional Retry-After delay."""

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        return max(0.0, float(header_value.strip()))
    except ValueError:
        return None


def _parse_tap_json(payload: Any) -> tuple[list[dict[str, Any]], bool, bool]:
    """Parse TAP JSON response into ``(rows, overflow_flag, error_flag)``."""
    if isinstance(payload, list):
        return [dict(item) for item in payload if isinstance(item, dict)], False, False
    if not isinstance(payload, dict):
        return [], False, True
    query_status = str(payload.get("query_status", "")).upper()
    if query_status == "ERROR":
        return [], False, True
    overflow = query_status == "OVERFLOW"
    if isinstance(payload.get("rows"), list):
        return [dict(r) for r in payload["rows"] if isinstance(r, dict)], overflow, False
    if isinstance(payload.get("data"), list) and isinstance(payload.get("metadata"), list):
        names = [str(col.get("name", f"col_{i}")) for i, col in enumerate(payload["metadata"])]
        rows: list[dict[str, Any]] = []
        for raw_row in payload["data"]:
            if isinstance(raw_row, dict):
                rows.append(dict(raw_row))
            elif isinstance(raw_row, list):
                rows.append(dict(zip(names, raw_row, strict=False)))
        return rows, overflow, False
    return [], overflow, True


def _parse_votable_xml(xml_text: str) -> tuple[list[dict[str, Any]], bool, bool]:
    """Parse minimal VOTable XML into ``(rows, overflow_flag, error_flag)``."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return [], False, True

    overflow = False
    has_error = False
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "INFO" and elem.attrib.get("name", "").upper() == "QUERY_STATUS":
            val = elem.attrib.get("value", "").upper()
            if val == "OVERFLOW":
                overflow = True
            elif val == "ERROR":
                has_error = True
    if has_error:
        return [], overflow, True

    field_names = [
        elem.attrib.get("name", f"col_{idx}")
        for idx, elem in enumerate(e for e in root.iter() if e.tag.split("}")[-1] == "FIELD")
    ]
    rows: list[dict[str, Any]] = []
    for elem in root.iter():
        if elem.tag.split("}")[-1] != "TR":
            continue
        vals = [td.text or "" for td in elem if td.tag.split("}")[-1] == "TD"]
        if field_names:
            rows.append(dict(zip(field_names, vals, strict=False)))
        else:
            rows.append({f"col_{i}": v for i, v in enumerate(vals)})
    return rows, overflow, False


class HttpxArchiveClient:
    """``httpx.AsyncClient`` implementation of ``astrav.core.ports.ArchiveClient``."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        user_agent: str = "astrav/0.1.0",
    ) -> None:
        self._client = client
        self._user_agent = user_agent

    async def _request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        timeout_s: float = 30.0,
    ) -> httpx.Response | None:
        headers = {"User-Agent": self._user_agent}
        try:
            if self._client is not None:
                resp = await self._client.request(
                    method, url, params=params, data=data, headers=headers, timeout=timeout_s
                )
            else:
                async with httpx.AsyncClient(headers=headers, timeout=timeout_s) as client:
                    resp = await client.request(method, url, params=params, data=data)
        except httpx.TimeoutException:
            return None

        if resp.status_code in (429, 502, 503, 504):
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            msg = f"Archive HTTP {resp.status_code} for {url}"
            raise RetryableArchiveError(msg, retry_after_s=retry_after)
        resp.raise_for_status()
        return resp

    async def query_tap(
        self,
        endpoint: str,
        adql: str,
        *,
        maxrec: int,
        timeout_s: float = 30.0,
    ) -> tuple[FetchStatus, list[dict[str, Any]]]:
        """Run a synchronous TAP query and return quad-state ``FetchStatus`` plus rows."""
        resp = await self._request(
            "POST",
            endpoint,
            data={
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "json",
                "MAXREC": str(maxrec),
                "QUERY": adql,
            },
            timeout_s=timeout_s,
        )
        if resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, []

        content_type = resp.headers.get("content-type", "").lower()
        text = resp.text.strip()
        if "json" in content_type or text.startswith(("{", "[")):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return FetchStatus.TIMEOUT_UNVERIFIED, []
            rows, overflow, has_error = _parse_tap_json(parsed)
        elif text.startswith("<"):
            rows, overflow, has_error = _parse_votable_xml(text)
        else:
            # Never misclassify unrecognized/malformed TAP responses as EMPTY_VERIFIED.
            return FetchStatus.TIMEOUT_UNVERIFIED, []

        if has_error:
            return FetchStatus.TIMEOUT_UNVERIFIED, []
        if overflow or len(rows) >= maxrec:
            return FetchStatus.TRUNCATED_ABORT, rows
        if not rows:
            return FetchStatus.EMPTY_VERIFIED, []
        return FetchStatus.OK, rows

    async def fetch_bytes(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[FetchStatus, bytes]:
        """Fetch raw cutout/artifact bytes with timeout classification."""
        resp = await self._request("GET", url, params=params, timeout_s=timeout_s)
        if resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, b""
        content = resp.content
        if not content:
            return FetchStatus.EMPTY_VERIFIED, b""
        return FetchStatus.OK, content
