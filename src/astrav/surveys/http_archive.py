"""HTTP/TAP implementation of ``ArchiveClient`` using ``httpx``."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx

from astrav.core.schemas import FetchStatus


class RetryableArchiveError(RuntimeError):
    """Raised on transient HTTP 429/5xx archive errors with optional Retry-After delay."""

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


def load_env_secret(key: str, *, env_path: str | Path = ".env") -> str | None:
    """Read a secret from process environment or local ``.env`` without logging its value."""
    direct = os.environ.get(key)
    if direct:
        return direct.strip()
    path = Path(env_path)
    if not path.is_file():
        return None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            cleaned = v.strip().strip('"').strip("'")
            return cleaned or None
    return None


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        return max(0.0, float(header_value.strip()))
    except ValueError:
        return None


def _parse_irsa_votable_json(votable: dict[str, Any]) -> tuple[list[dict[str, Any]], bool, bool]:
    """Parse IRSA TAP JSON-wrapped VOTABLE payload into ``(rows, overflow, error)``."""
    resources = votable.get("RESOURCE_ARRAY")
    if not isinstance(resources, list):
        single = votable.get("RESOURCE")
        resources = [single] if isinstance(single, dict) else []

    overflow = False
    has_error = False
    rows: list[dict[str, Any]] = []
    for res in resources:
        if not isinstance(res, dict):
            continue
        infos = res.get("INFO_ARRAY") or []
        if isinstance(infos, dict):
            infos = [infos]
        for info in infos:
            if not isinstance(info, dict):
                continue
            attrs = info.get("<xmlattr>", info)
            if str(attrs.get("name", "")).upper() == "QUERY_STATUS":
                val = str(attrs.get("value", "")).upper()
                if val == "OVERFLOW":
                    overflow = True
                elif val == "ERROR":
                    has_error = True
        if has_error:
            return [], overflow, True

        table = res.get("TABLE")
        if not isinstance(table, dict):
            continue
        fields = table.get("FIELD_ARRAY") or []
        names = [
            str((f.get("<xmlattr>", f) if isinstance(f, dict) else {}).get("name", f"col_{i}"))
            for i, f in enumerate(fields)
        ]
        data_node = table.get("DATA") or {}
        tabledata = data_node.get("TABLEDATA") if isinstance(data_node, dict) else None
        if isinstance(tabledata, list):
            for raw_row in tabledata:
                if isinstance(raw_row, list):
                    rows.append(dict(zip(names, raw_row, strict=False)))
                elif isinstance(raw_row, dict):
                    rows.append(dict(raw_row))
    return rows, overflow, has_error


def _parse_tap_json(payload: Any) -> tuple[list[dict[str, Any]], bool, bool]:
    """Parse TAP JSON response into ``(rows, overflow_flag, error_flag)``."""
    if isinstance(payload, list):
        return [dict(item) for item in payload if isinstance(item, dict)], False, False
    if not isinstance(payload, dict):
        return [], False, True
    if isinstance(payload.get("VOTABLE"), dict):
        return _parse_irsa_votable_json(payload["VOTABLE"])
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


def parse_tabular_text(
    text: str,
    *,
    content_type: str = "",
    maxrec: int,
) -> tuple[FetchStatus, list[dict[str, Any]]]:
    """Parse JSON or VOTable XML text and enforce the ``row_count < maxrec`` guard."""
    stripped = text.strip()
    if "json" in content_type.lower() or stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return FetchStatus.TIMEOUT_UNVERIFIED, []
        rows, overflow, has_error = _parse_tap_json(parsed)
    elif stripped.startswith("<"):
        rows, overflow, has_error = _parse_votable_xml(stripped)
    else:
        return FetchStatus.TIMEOUT_UNVERIFIED, []

    if has_error:
        return FetchStatus.TIMEOUT_UNVERIFIED, []
    if overflow or len(rows) >= maxrec:
        return FetchStatus.TRUNCATED_ABORT, rows
    if not rows:
        return FetchStatus.EMPTY_VERIFIED, []
    return FetchStatus.OK, rows


def _classify_tap_response(
    resp: httpx.Response,
    *,
    maxrec: int,
) -> tuple[FetchStatus, list[dict[str, Any]]]:
    if resp.status_code >= 400:
        return FetchStatus.TIMEOUT_UNVERIFIED, []
    return parse_tabular_text(
        resp.text,
        content_type=resp.headers.get("content-type", ""),
        maxrec=maxrec,
    )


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
        files: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        timeout_s: float = 30.0,
        follow_redirects: bool = True,
        allow_404_empty: bool = False,
        return_error_response: bool = False,
    ) -> httpx.Response | None:
        req_headers = {"User-Agent": self._user_agent}
        if headers:
            req_headers.update(headers)
        try:
            if self._client is not None:
                if cookies:
                    self._client.cookies.update(cookies)
                resp = await self._client.request(
                    method,
                    url,
                    params=params,
                    data=data,
                    files=files,
                    headers=req_headers,
                    timeout=timeout_s,
                    follow_redirects=follow_redirects,
                )
            else:
                async with httpx.AsyncClient(
                    headers=req_headers,
                    cookies=cookies,
                    timeout=timeout_s,
                    follow_redirects=follow_redirects,
                ) as client:
                    resp = await client.request(
                        method,
                        url,
                        params=params,
                        data=data,
                        files=files,
                    )
        except (httpx.TimeoutException, httpx.RequestError):
            return None

        if resp.status_code == 408:
            return None
        if resp.status_code in (429, 502, 503, 504):
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            msg = f"Archive HTTP {resp.status_code} for {url}"
            raise RetryableArchiveError(msg, retry_after_s=retry_after)
        if allow_404_empty and resp.status_code == 404:
            return resp
        if not follow_redirects and resp.status_code in (301, 302, 303, 307, 308):
            return resp
        if resp.status_code >= 400:
            return resp if return_error_response else None
        return resp

    async def login_form(
        self,
        url: str,
        *,
        data: dict[str, str],
        timeout_s: float = 30.0,
    ) -> tuple[FetchStatus, dict[str, str]]:
        """Authenticate against a form login endpoint and return session cookies."""
        resp = await self._request("POST", url, data=data, timeout_s=timeout_s)
        if resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, {}
        cookies = dict(resp.cookies.items())
        if self._client is not None:
            for k, v in self._client.cookies.items():
                cookies.setdefault(k, v)
        return FetchStatus.OK, cookies

    async def query_tap(
        self,
        endpoint: str,
        adql: str,
        *,
        maxrec: int,
        timeout_s: float = 30.0,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        tap_format: str = "json",
    ) -> tuple[FetchStatus, list[dict[str, Any]]]:
        """Run a synchronous TAP query with auto-fallback from JSON to VOTable on HTTP 400."""
        resp = await self._request(
            "POST",
            endpoint,
            data={
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": tap_format,
                "MAXREC": str(maxrec),
                "QUERY": adql,
            },
            headers=headers,
            cookies=cookies,
            timeout_s=timeout_s,
            return_error_response=True,
        )
        if resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, []
        if resp.status_code == 400 and tap_format.lower() == "json":
            resp = await self._request(
                "POST",
                endpoint,
                data={
                    "REQUEST": "doQuery",
                    "LANG": "ADQL",
                    "FORMAT": "votable",
                    "MAXREC": str(maxrec),
                    "QUERY": adql,
                },
                headers=headers,
                cookies=cookies,
                timeout_s=timeout_s,
                return_error_response=True,
            )
            if resp is None:
                return FetchStatus.TIMEOUT_UNVERIFIED, []
        return _classify_tap_response(resp, maxrec=maxrec)

    async def query_gator(
        self,
        endpoint: str,
        params: dict[str, Any],
        *,
        maxrec: int,
        timeout_s: float = 45.0,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
    ) -> tuple[FetchStatus, list[dict[str, Any]]]:
        """Execute an IRSA Gator cone query returning VOTable XML with MAXREC guard."""
        req_params = dict(params)
        req_params.setdefault("outfmt", "3")
        return await self.query_scs(
            endpoint,
            req_params,
            maxrec=maxrec,
            timeout_s=timeout_s,
            headers=headers,
            cookies=cookies,
        )

    async def query_scs(
        self,
        endpoint: str,
        params: dict[str, Any],
        *,
        maxrec: int,
        timeout_s: float = 45.0,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
    ) -> tuple[FetchStatus, list[dict[str, Any]]]:
        """Execute a Simple Cone Search / tabular GET returning VOTable/JSON with MAXREC guard."""
        resp = await self._request(
            "GET",
            endpoint,
            params=params,
            headers=headers,
            cookies=cookies,
            timeout_s=timeout_s,
        )
        if resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, []
        return _classify_tap_response(resp, maxrec=maxrec)

    async def query_tap_upload(
        self,
        endpoint: str,
        adql: str,
        *,
        upload_name: str,
        upload_votable: bytes | str,
        maxrec: int,
        timeout_s: float = 60.0,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        async_mode: bool = True,
        cleanup_job: bool = True,
        poll_interval_s: float = 0.2,
        max_polls: int = 120,
    ) -> tuple[FetchStatus, list[dict[str, Any]]]:
        """Run a TAP ``TAP_UPLOAD`` query (UWS async with DELETE cleanup, or sync fallback)."""
        votable_bytes = (
            upload_votable.encode("utf-8") if isinstance(upload_votable, str) else upload_votable
        )
        files = {upload_name: (f"{upload_name}.xml", votable_bytes, "application/x-votable+xml")}
        form_data: dict[str, Any] = {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "json",
            "MAXREC": str(maxrec),
            "UPLOAD": f"{upload_name},param:{upload_name}",
            "QUERY": adql,
        }

        if not async_mode:
            resp = await self._request(
                "POST",
                endpoint,
                data=form_data,
                files=files,
                headers=headers,
                cookies=cookies,
                timeout_s=timeout_s,
            )
            if resp is None:
                return FetchStatus.TIMEOUT_UNVERIFIED, []
            return _classify_tap_response(resp, maxrec=maxrec)

        form_data["PHASE"] = "RUN"
        submit_resp = await self._request(
            "POST",
            endpoint,
            data=form_data,
            files=files,
            headers=headers,
            cookies=cookies,
            timeout_s=timeout_s,
            follow_redirects=False,
        )
        if submit_resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, []

        location = submit_resp.headers.get("Location") or submit_resp.headers.get("location")
        if not location:
            return _classify_tap_response(submit_resp, maxrec=maxrec)

        job_url = str(httpx.URL(endpoint).join(location)).rstrip("/")
        try:
            phase = ""
            for _ in range(max(1, max_polls)):
                phase_resp = await self._request(
                    "GET",
                    f"{job_url}/phase",
                    headers=headers,
                    cookies=cookies,
                    timeout_s=timeout_s,
                )
                if phase_resp is None:
                    return FetchStatus.TIMEOUT_UNVERIFIED, []
                phase = phase_resp.text.strip().upper()
                if phase == "COMPLETED":
                    break
                if phase in ("ERROR", "ABORTED", "HELD"):
                    return FetchStatus.TIMEOUT_UNVERIFIED, []
                if poll_interval_s > 0.0:
                    await asyncio.sleep(poll_interval_s)
            else:
                return FetchStatus.TIMEOUT_UNVERIFIED, []

            result_resp = await self._request(
                "GET",
                f"{job_url}/results/result",
                headers=headers,
                cookies=cookies,
                timeout_s=timeout_s,
            )
            if result_resp is None:
                return FetchStatus.TIMEOUT_UNVERIFIED, []
            return _classify_tap_response(result_resp, maxrec=maxrec)
        finally:
            if cleanup_job:
                with contextlib.suppress(Exception):
                    await self._request(
                        "DELETE",
                        job_url,
                        headers=headers,
                        cookies=cookies,
                        timeout_s=min(timeout_s, 15.0),
                        allow_404_empty=True,
                    )

    async def fetch_bytes(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[FetchStatus, bytes]:
        """Fetch raw cutout/artifact bytes with timeout and 404 empty classification."""
        resp = await self._request(
            "GET",
            url,
            params=params,
            headers=headers,
            cookies=cookies,
            timeout_s=timeout_s,
            allow_404_empty=True,
        )
        if resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, b""
        if resp.status_code == 404:
            return FetchStatus.EMPTY_VERIFIED, b""
        content = resp.content
        if not content:
            return FetchStatus.EMPTY_VERIFIED, b""
        return FetchStatus.OK, content

    async def fetch_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[FetchStatus, Any]:
        """Fetch and decode a JSON REST endpoint with explicit quad-state status."""
        resp = await self._request(
            "GET",
            url,
            params=params,
            headers=headers,
            cookies=cookies,
            timeout_s=timeout_s,
            allow_404_empty=True,
        )
        if resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, None
        if resp.status_code in (204, 404):
            return FetchStatus.EMPTY_VERIFIED, None
        text = resp.text.strip()
        if not text:
            return FetchStatus.EMPTY_VERIFIED, None
        try:
            return FetchStatus.OK, json.loads(text)
        except json.JSONDecodeError:
            return FetchStatus.TIMEOUT_UNVERIFIED, None
