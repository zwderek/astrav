"""HTTP/TAP implementation of ``ArchiveClient`` using ``httpx``."""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import json
import logging
import os
import warnings
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning

from astrav.core.schemas import FetchStatus

logger = logging.getLogger(__name__)

FITS_MAGIC_PREFIX = b"SIMPLE  ="
GZIP_MAGIC_PREFIX = b"\x1f\x8b"
RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
MAX_RETRY_AFTER_S = 60.0


class RetryableArchiveError(RuntimeError):
    """Raised on transient transport or HTTP 408/429/5xx errors with optional Retry-After delay."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_s: float | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s
        self.status_code = status_code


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


def _safe_url_for_log(url: str) -> str:
    """Strip query parameters from a URL before logging."""
    try:
        return str(httpx.URL(url).copy_with(query=None))
    except Exception:
        return url.split("?", 1)[0]


def _parse_retry_after(
    header_value: str | None,
    *,
    max_delay_s: float = MAX_RETRY_AFTER_S,
) -> float | None:
    """Parse numeric or HTTP-date ``Retry-After`` header, capped at ``max_delay_s``."""
    if not header_value:
        return None
    cleaned = header_value.strip()
    if not cleaned:
        return None
    try:
        return min(max(0.0, float(cleaned)), max_delay_s)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta_s = (dt - datetime.now(UTC)).total_seconds()
        return min(max(0.0, delta_s), max_delay_s)
    except (TypeError, ValueError):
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


def _parse_votable_xml(xml_text: str) -> tuple[list[dict[str, Any]], bool, bool, bool]:
    """Parse minimal VOTable XML into ``(rows, overflow, error, unsupported_binary)``."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return [], False, True, False

    overflow = False
    has_error = False
    has_binary = False
    has_tabledata = False
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "INFO" and elem.attrib.get("name", "").upper() == "QUERY_STATUS":
            val = elem.attrib.get("value", "").upper()
            if val == "OVERFLOW":
                overflow = True
            elif val == "ERROR":
                has_error = True
        elif tag in ("BINARY", "BINARY2"):
            has_binary = True
        elif tag == "TABLEDATA":
            has_tabledata = True
    if has_error:
        return [], overflow, True, False
    if has_binary and not has_tabledata:
        return [], overflow, False, True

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
    return rows, overflow, False, False


def parse_tabular_text(
    text: str,
    *,
    content_type: str = "",
    maxrec: int,
) -> tuple[FetchStatus, list[dict[str, Any]]]:
    """Parse JSON or VOTable XML text and enforce the ``row_count < maxrec`` guard."""
    stripped = text.strip()
    unsupported_binary = False
    if "json" in content_type.lower() or stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return FetchStatus.TIMEOUT_UNVERIFIED, []
        rows, overflow, has_error = _parse_tap_json(parsed)
    elif stripped.startswith("<"):
        rows, overflow, has_error, unsupported_binary = _parse_votable_xml(stripped)
    else:
        return FetchStatus.TIMEOUT_UNVERIFIED, []

    if unsupported_binary:
        logger.warning("Rejected unparsed binary VOTable stream (<BINARY>/<BINARY2>)")
        return FetchStatus.CLIENT_ERROR, []
    if has_error:
        return FetchStatus.TIMEOUT_UNVERIFIED, []
    if overflow or len(rows) >= maxrec:
        return FetchStatus.TRUNCATED_ABORT, rows
    if not rows:
        return FetchStatus.EMPTY_VERIFIED, []
    return FetchStatus.OK, rows


def has_fits_magic(source: bytes | str | Path) -> bool:
    """Return True when raw or gzip-compressed bytes/file start with FITS ``SIMPLE  =`` magic."""
    if isinstance(source, bytes):
        if not source:
            return False
        if source.startswith(FITS_MAGIC_PREFIX):
            return True
        if source.startswith(GZIP_MAGIC_PREFIX):
            try:
                with gzip.GzipFile(fileobj=BytesIO(source)) as gz:
                    prefix = gz.read(len(FITS_MAGIC_PREFIX))
                return prefix.startswith(FITS_MAGIC_PREFIX)
            except Exception:
                return False
        return False

    path = Path(source)
    if not path.is_file():
        return False
    try:
        with path.open("rb") as handle:
            head = handle.read(len(FITS_MAGIC_PREFIX))
        if head.startswith(FITS_MAGIC_PREFIX):
            return True
        if head.startswith(GZIP_MAGIC_PREFIX):
            with gzip.open(path, "rb") as gz:
                prefix = gz.read(len(FITS_MAGIC_PREFIX))
            return prefix.startswith(FITS_MAGIC_PREFIX)
    except Exception:
        return False
    return False


def _plane_has_zero_masked_core(plane: np.ndarray, *, core_radius_px: int = 2) -> bool:
    """Return True when a 2-D image plane has an all-zero/non-finite central core box."""
    if plane.ndim != 2:
        return False
    ny, nx = plane.shape
    min_side = 2 * core_radius_px + 1
    if ny < min_side or nx < min_side:
        return False
    cy = ny // 2
    cx = nx // 2
    core = plane[
        cy - core_radius_px : cy + core_radius_px + 1,
        cx - core_radius_px : cx + core_radius_px + 1,
    ]
    finite = np.isfinite(core)
    return not bool(np.any(finite & (core != 0.0)))


def _iter_2d_planes(arr: np.ndarray) -> list[np.ndarray]:
    if arr.ndim < 2 or arr.size == 0:
        return []
    if arr.ndim == 2:
        return [arr]
    reshaped = arr.reshape((-1, arr.shape[-2], arr.shape[-1]))
    return [reshaped[i] for i in range(reshaped.shape[0])]


def _hdul_has_finite_pixels(
    hdul: fits.HDUList,
    *,
    reject_zero_core: bool = True,
    core_radius_px: int = 2,
) -> bool:
    for hdu in hdul:
        if hdu.data is None:
            continue
        arr = np.asarray(hdu.data)
        if arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
            continue
        finite = np.isfinite(arr)
        if not bool(np.any(finite & (arr != 0.0))):
            continue
        if not reject_zero_core or arr.ndim < 2:
            return True
        for plane in _iter_2d_planes(arr):
            plane_finite = np.isfinite(plane)
            if not bool(np.any(plane_finite & (plane != 0.0))):
                continue
            if not _plane_has_zero_masked_core(plane, core_radius_px=core_radius_px):
                return True
    return False


def _hdul_has_zero_masked_core(hdul: fits.HDUList, *, core_radius_px: int = 2) -> bool:
    saw_nonzero_plane = False
    for hdu in hdul:
        if hdu.data is None:
            continue
        arr = np.asarray(hdu.data)
        if arr.size == 0 or arr.ndim < 2 or not np.issubdtype(arr.dtype, np.number):
            continue
        for plane in _iter_2d_planes(arr):
            plane_finite = np.isfinite(plane)
            if not bool(np.any(plane_finite & (plane != 0.0))):
                continue
            saw_nonzero_plane = True
            if not _plane_has_zero_masked_core(plane, core_radius_px=core_radius_px):
                return False
    return saw_nonzero_plane


def _open_fits_hdul_check(
    source: bytes | str | Path,
    predicate: Any,
) -> bool:
    if isinstance(source, bytes):
        if not has_fits_magic(source):
            return False
        raw = source
        if raw.startswith(GZIP_MAGIC_PREFIX):
            try:
                raw = gzip.decompress(raw)
            except Exception:
                return False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", VerifyWarning)
                with fits.open(BytesIO(raw), memmap=False) as hdul:
                    return bool(predicate(hdul))
        except Exception:
            return False

    path = Path(source)
    if not has_fits_magic(path):
        return False
    try:
        with path.open("rb") as handle:
            is_gzip = handle.read(len(GZIP_MAGIC_PREFIX)).startswith(GZIP_MAGIC_PREFIX)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", VerifyWarning)
            if is_gzip:
                with gzip.open(path, "rb") as gz, fits.open(gz, memmap=False) as hdul:
                    return bool(predicate(hdul))
            try:
                with fits.open(path, memmap=True) as hdul:
                    return bool(predicate(hdul))
            except ValueError:
                with fits.open(path, memmap=False) as hdul:
                    return bool(predicate(hdul))
    except Exception:
        return False


def fits_has_zero_masked_core(
    source: bytes | str | Path,
    *,
    core_radius_px: int = 2,
) -> bool:
    """Return True when a nonzero FITS image has a literal zero/non-finite central core."""
    return _open_fits_hdul_check(
        source,
        lambda hdul: _hdul_has_zero_masked_core(hdul, core_radius_px=core_radius_px),
    )


def fits_has_finite_pixels(
    source: bytes | str | Path,
    *,
    reject_zero_core: bool = True,
    core_radius_px: int = 2,
) -> bool:
    """Return True when a FITS buffer has nonzero finite pixels and an unmasked central core."""
    return _open_fits_hdul_check(
        source,
        lambda hdul: _hdul_has_finite_pixels(
            hdul,
            reject_zero_core=reject_zero_core,
            core_radius_px=core_radius_px,
        ),
    )


def _http_error_status(status_code: int, *, url: str | None = None) -> FetchStatus:
    """Map non-retryable HTTP 4xx (excluding 408/429) to CLIENT_ERROR and log status."""
    if 400 <= status_code < 500 and status_code not in (408, 429):
        logger.warning(
            "Archive HTTP %d client error for %s",
            status_code,
            _safe_url_for_log(url) if url else "<unknown>",
        )
        return FetchStatus.CLIENT_ERROR
    return FetchStatus.TIMEOUT_UNVERIFIED


def _classify_tap_response(
    resp: httpx.Response,
    *,
    maxrec: int,
    url: str | None = None,
) -> tuple[FetchStatus, list[dict[str, Any]]]:
    if resp.status_code >= 400:
        return _http_error_status(resp.status_code, url=url or str(resp.url)), []
    return parse_tabular_text(
        resp.text,
        content_type=resp.headers.get("content-type", ""),
        maxrec=maxrec,
    )


def _format_cookie_header(cookies: dict[str, str]) -> str:
    """Serialize a host-scoped cookie dict into a single RFC 6265 Cookie header."""
    return "; ".join(f"{k}={v}" for k, v in cookies.items() if k)


def _extract_response_cookies(resp: httpx.Response) -> dict[str, str]:
    """Extract Set-Cookie pairs strictly from this response chain (never other hosts)."""
    cookies: dict[str, str] = {}
    for hop in (*resp.history, resp):
        for k, v in hop.cookies.items():
            cookies[k] = v
    return cookies


class HttpxArchiveClient:
    """Pooled ``httpx.AsyncClient`` implementation of ``astrav.core.ports.ArchiveClient``."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        user_agent: str = "astrav/0.1.0",
        max_connections: int = 32,
        max_keepalive_connections: int = 16,
        keepalive_expiry_s: float = 60.0,
    ) -> None:
        self._client = client
        self._owns_client = client is None
        self._user_agent = user_agent
        self._limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
            keepalive_expiry=keepalive_expiry_s,
        )

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                headers={"User-Agent": self._user_agent},
                limits=self._limits,
            )
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        """Close the owned pooled ``httpx.AsyncClient`` transport if created internally."""
        if self._owns_client and self._client is not None:
            client = self._client
            self._client = None
            await client.aclose()

    async def __aenter__(self) -> HttpxArchiveClient:
        self._get_client()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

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
        if cookies:
            cookie_val = _format_cookie_header(cookies)
            if cookie_val:
                existing = req_headers.get("Cookie")
                req_headers["Cookie"] = f"{existing}; {cookie_val}" if existing else cookie_val
        client = self._get_client()
        try:
            resp = await client.request(
                method,
                url,
                params=params,
                data=data,
                files=files,
                headers=req_headers,
                timeout=timeout_s,
                follow_redirects=follow_redirects,
            )
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            msg = f"Archive {type(exc).__name__} for {_safe_url_for_log(url)}"
            raise RetryableArchiveError(msg) from exc

        # Keep the shared pooled AsyncClient cookie jar free of cross-host session cookies,
        # clearing cookies set on intermediate redirect hops as well as the final response.
        for hop in (*resp.history, resp):
            if not hop.cookies:
                continue
            hop_host = hop.url.host
            for cookie_name in list(hop.cookies):
                with contextlib.suppress(Exception):
                    client.cookies.delete(cookie_name, domain=hop_host)
                with contextlib.suppress(Exception):
                    client.cookies.delete(cookie_name)

        if resp.status_code in RETRYABLE_HTTP_STATUS_CODES:
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            msg = f"Archive HTTP {resp.status_code} for {_safe_url_for_log(url)}"
            raise RetryableArchiveError(
                msg,
                retry_after_s=retry_after,
                status_code=resp.status_code,
            )
        if allow_404_empty and resp.status_code == 404:
            return resp
        if not follow_redirects and resp.status_code in (301, 302, 303, 307, 308):
            return resp
        if resp.status_code >= 400:
            if return_error_response:
                return resp
            _http_error_status(resp.status_code, url=url)
            return None
        return resp

    async def login_form(
        self,
        url: str,
        *,
        data: dict[str, str],
        timeout_s: float = 30.0,
    ) -> tuple[FetchStatus, dict[str, str]]:
        """Authenticate against a form login endpoint and return session cookies."""
        resp = await self._request(
            "POST",
            url,
            data=data,
            timeout_s=timeout_s,
            return_error_response=True,
        )
        if resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, {}
        if resp.status_code >= 400:
            return _http_error_status(resp.status_code, url=url), {}
        return FetchStatus.OK, _extract_response_cookies(resp)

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
                    "FORMAT": "votable/td",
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
        return _classify_tap_response(resp, maxrec=maxrec, url=endpoint)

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
            return_error_response=True,
        )
        if resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, []
        return _classify_tap_response(resp, maxrec=maxrec, url=endpoint)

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
        poll_interval_s: float = 0.5,
        max_polls: int = 240,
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
                return_error_response=True,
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
            return_error_response=True,
        )
        if submit_resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, []
        if submit_resp.status_code >= 400:
            return _http_error_status(submit_resp.status_code, url=endpoint), []

        location = submit_resp.headers.get("Location") or submit_resp.headers.get("location")
        if not location:
            return _classify_tap_response(submit_resp, maxrec=maxrec, url=endpoint)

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
        """Fetch raw cutout/artifact bytes with explicit 4xx CLIENT_ERROR classification."""
        resp = await self._request(
            "GET",
            url,
            params=params,
            headers=headers,
            cookies=cookies,
            timeout_s=timeout_s,
            return_error_response=True,
        )
        if resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, b""
        if resp.status_code >= 400:
            return _http_error_status(resp.status_code, url=url), b""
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
        """Fetch and decode a JSON REST endpoint with explicit 4xx CLIENT_ERROR status."""
        resp = await self._request(
            "GET",
            url,
            params=params,
            headers=headers,
            cookies=cookies,
            timeout_s=timeout_s,
            return_error_response=True,
        )
        if resp is None:
            return FetchStatus.TIMEOUT_UNVERIFIED, None
        if resp.status_code == 204:
            return FetchStatus.EMPTY_VERIFIED, None
        if resp.status_code >= 400:
            return _http_error_status(resp.status_code, url=url), None
        text = resp.text.strip()
        if not text:
            return FetchStatus.EMPTY_VERIFIED, None
        try:
            return FetchStatus.OK, json.loads(text)
        except json.JSONDecodeError:
            return FetchStatus.CLIENT_ERROR, None
