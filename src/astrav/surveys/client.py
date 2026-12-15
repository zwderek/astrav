"""Core-managed ``SurveyClient`` enforcing leases, retries, LRU disk cache, and MAXREC guard."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from pathlib import Path
from typing import Any, TypeVar

from tenacity import AsyncRetrying, RetryCallState, retry_if_exception_type, stop_after_attempt

from astrav.core.ports import ArchiveClient, RateLimitLease
from astrav.core.schemas import FetchStatus, SurveyPayload
from astrav.surveys.http_archive import (
    MAX_RETRY_AFTER_S,
    HttpxArchiveClient,
    RetryableArchiveError,
    has_fits_magic,
    parse_tabular_text,
)

# Process-wide O(1) cache byte counter keyed by resolved cache directory path.
_CACHE_BYTES_BY_DIR: dict[Path, int] = {}

OUT_OF_FOOTPRINT_HINTS: tuple[str, ...] = (
    "not covered",
    "outside",
    "no mosaic",
    "out of footprint",
    "no data available",
    "no image",
)

T = TypeVar("T")


@asynccontextmanager
async def _noop_lease(host: str) -> AsyncGenerator[str, None]:
    yield f"unleased:{host}"


class SurveyClient:
    """Core-managed network client injected into ``SurveyPlugin`` implementations."""

    def __init__(
        self,
        *,
        archive_client: ArchiveClient | None = None,
        rate_limit_lease: RateLimitLease | None = None,
        cache_dir: str | Path = "./data/cache",
        cache_max_bytes: int = 25 * 1024**3,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        max_concurrent_jobs_per_host: int = 3,
        retry_base_delay_s: float = 0.5,
        retry_max_delay_s: float = MAX_RETRY_AFTER_S,
    ) -> None:
        self.archive_client: ArchiveClient = archive_client or HttpxArchiveClient()
        self.rate_limit_lease: RateLimitLease | None = rate_limit_lease
        self.cache_dir = Path(cache_dir)
        self.cache_max_bytes = cache_max_bytes
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.max_concurrent_jobs_per_host = max(1, max_concurrent_jobs_per_host)
        self.retry_base_delay_s = max(0.0, retry_base_delay_s)
        self.retry_max_delay_s = max(0.0, min(retry_max_delay_s, MAX_RETRY_AFTER_S))
        self._host_cookies: dict[str, dict[str, str]] = {}
        self._host_semaphores: dict[str, asyncio.Semaphore] = {}

    async def aclose(self) -> None:
        """Close the underlying pooled archive transport if supported."""
        if isinstance(self.archive_client, HttpxArchiveClient):
            await self.archive_client.aclose()
        else:
            closer = getattr(self.archive_client, "aclose", None)
            if callable(closer):
                res = closer()
                if asyncio.iscoroutine(res):
                    await res

    async def __aenter__(self) -> SurveyClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    def _cache_dir_key(self) -> Path:
        return self.cache_dir.resolve()

    def _ensure_cache_bytes_seeded(self) -> int:
        key = self._cache_dir_key()
        total = _CACHE_BYTES_BY_DIR.get(key)
        if total is None:
            total = 0
            if self.cache_dir.exists():
                for p in self.cache_dir.rglob("*"):
                    if p.suffix == ".tmp":
                        continue
                    try:
                        if p.is_file():
                            total += p.stat().st_size
                    except FileNotFoundError:
                        continue
            _CACHE_BYTES_BY_DIR[key] = total
        return total

    @property
    def cache_total_bytes(self) -> int:
        """Return current tracked byte count for ``self.cache_dir``."""
        return self._ensure_cache_bytes_seeded()

    def _write_cache_bytes(self, path: Path, raw: bytes) -> None:
        key = self._cache_dir_key()
        total = self._ensure_cache_bytes_seeded()
        try:
            old_size = path.stat().st_size
        except FileNotFoundError:
            old_size = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
        try:
            tmp_path.write_bytes(raw)
            os.replace(tmp_path, path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        new_total = max(0, total - old_size) + len(raw)
        _CACHE_BYTES_BY_DIR[key] = new_total
        if new_total > self.cache_max_bytes:
            self.prune_cache()

    def _unlink_cache_file(self, path: Path) -> None:
        key = self._cache_dir_key()
        try:
            old_size = path.stat().st_size
        except FileNotFoundError:
            old_size = 0
        path.unlink(missing_ok=True)
        if key in _CACHE_BYTES_BY_DIR and old_size > 0:
            _CACHE_BYTES_BY_DIR[key] = max(0, _CACHE_BYTES_BY_DIR[key] - old_size)

    @staticmethod
    def _query_hash(parts: dict[str, Any]) -> str:
        canonical = json.dumps(parts, allow_nan=False, sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str, suffix: str) -> Path:
        return self.cache_dir / f"{key}{suffix}"

    def _host_semaphore(self, host: str) -> asyncio.Semaphore:
        sem = self._host_semaphores.get(host)
        if sem is None:
            sem = asyncio.Semaphore(self.max_concurrent_jobs_per_host)
            self._host_semaphores[host] = sem
        return sem

    def has_session_cookies(self, host: str) -> bool:
        """Return True if an authenticated session cookie is cached in memory for ``host``."""
        return bool(self._host_cookies.get(host))

    async def authenticate_form(
        self,
        host: str,
        login_url: str,
        *,
        username: str,
        password: str,
        timeout_s: float | None = None,
    ) -> FetchStatus:
        """Authenticate against a form endpoint and cache session cookies in memory only."""
        if not isinstance(self.archive_client, HttpxArchiveClient):
            self._host_cookies[host] = {"mock_session": "authenticated"}
            return FetchStatus.OK

        eff_timeout = self.timeout_s if timeout_s is None else timeout_s
        archive = self.archive_client

        async def _login_call() -> tuple[FetchStatus, dict[str, str]]:
            return await archive.login_form(
                login_url,
                data={"username": username, "password": password},
                timeout_s=eff_timeout,
            )

        status, cookies = await self._run_with_retry(
            host, _login_call, (FetchStatus.TIMEOUT_UNVERIFIED, {})
        )
        if status == FetchStatus.OK:
            self._host_cookies[host] = cookies
        return status

    def prune_cache(self, max_bytes: int | None = None) -> int:
        """Evict oldest cached entries (LRU by mtime) until total size <= ``max_bytes``."""
        key = self._cache_dir_key()
        if not self.cache_dir.exists():
            _CACHE_BYTES_BY_DIR[key] = 0
            return 0
        limit = self.cache_max_bytes if max_bytes is None else max_bytes
        entries: list[tuple[float, int, Path]] = []
        for path in self.cache_dir.rglob("*"):
            if path.suffix == ".tmp":
                continue
            try:
                if not path.is_file():
                    continue
                st = path.stat()
            except FileNotFoundError:
                continue
            entries.append((st.st_mtime, st.st_size, path))
        entries.sort(key=lambda item: item[0])
        total = sum(size for _, size, _ in entries)
        removed = 0
        for _, size, path in entries:
            if total <= limit:
                break
            try:
                path.unlink()
                removed += 1
            except FileNotFoundError:
                pass
            total -= size
        _CACHE_BYTES_BY_DIR[key] = max(0, total)
        return removed

    def _touch(self, path: Path) -> None:
        now = time.time()
        with suppress(FileNotFoundError):
            os.utime(path, (now, now))

    def _acquire_lease(self, host: str) -> AbstractAsyncContextManager[str]:
        if self.rate_limit_lease is not None:
            return self.rate_limit_lease.acquire(host, ttl_s=self.timeout_s)
        return _noop_lease(host)

    def _retry_wait_seconds(self, retry_state: RetryCallState) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome is not None else None
        if isinstance(exc, RetryableArchiveError) and exc.retry_after_s is not None:
            return min(max(0.0, exc.retry_after_s), self.retry_max_delay_s)
        attempt_num = max(1, retry_state.attempt_number)
        exp_delay = self.retry_base_delay_s * (2.0 ** (attempt_num - 1))
        return min(exp_delay, self.retry_max_delay_s)

    async def _run_with_retry(
        self,
        host: str,
        operation: Callable[[], Awaitable[T]],
        default: T,
    ) -> T:
        """Run one archive request under per-host semaphore, lease, and exponential retry."""
        result = default
        retrying = AsyncRetrying(
            stop=stop_after_attempt(max(1, self.max_retries + 1)),
            wait=self._retry_wait_seconds,
            retry=retry_if_exception_type(RetryableArchiveError),
            reraise=True,
        )
        try:
            async for attempt in retrying:
                with attempt:
                    async with self._host_semaphore(host), self._acquire_lease(host):
                        result = await operation()
        except RetryableArchiveError:
            return default
        return result

    def _read_cached_payload(
        self,
        cache_file: Path,
        *,
        candidate_id: str,
        survey_name: str,
    ) -> SurveyPayload | None:
        if not cache_file.exists():
            return None
        try:
            self._touch(cache_file)
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        cached["candidate_id"] = candidate_id
        cached["survey_name"] = survey_name
        return SurveyPayload.model_validate(cached)

    def _write_cached_payload(self, cache_file: Path, payload: SurveyPayload) -> None:
        if payload.status in (FetchStatus.OK, FetchStatus.EMPTY_VERIFIED):
            self._write_cache_bytes(cache_file, payload.to_strict_json().encode("utf-8"))

    async def query_tap(
        self,
        survey_name: str,
        host: str,
        endpoint: str,
        adql: str,
        *,
        candidate_id: str,
        maxrec: int,
        timeout_s: float | None = None,
        headers: dict[str, str] | None = None,
        tap_format: str = "json",
    ) -> SurveyPayload:
        """Execute a rate-limited, cached TAP query with Anti-Denario MAXREC truncation abort."""
        query_sha = self._query_hash(
            {
                "kind": "tap",
                "endpoint": endpoint,
                "adql": adql,
                "maxrec": maxrec,
                "tap_format": tap_format,
            }
        )
        cache_file = self._cache_path(query_sha, ".json")
        cached = self._read_cached_payload(
            cache_file, candidate_id=candidate_id, survey_name=survey_name
        )
        if cached is not None:
            return cached

        eff_timeout = self.timeout_s if timeout_s is None else timeout_s
        cookies = self._host_cookies.get(host)

        async def _call() -> tuple[FetchStatus, list[dict[str, Any]]]:
            if isinstance(self.archive_client, HttpxArchiveClient):
                return await self.archive_client.query_tap(
                    endpoint,
                    adql,
                    maxrec=maxrec,
                    timeout_s=eff_timeout,
                    headers=headers,
                    cookies=cookies,
                    tap_format=tap_format,
                )
            return await self.archive_client.query_tap(
                endpoint,
                adql,
                maxrec=maxrec,
                timeout_s=eff_timeout,
            )

        status, records = await self._run_with_retry(
            host, _call, (FetchStatus.TIMEOUT_UNVERIFIED, [])
        )

        warnings: list[str] = []
        if status == FetchStatus.TRUNCATED_ABORT or len(records) >= maxrec:
            status = FetchStatus.TRUNCATED_ABORT
            warnings.append(f"tap_truncated_abort:row_count={len(records)}>=maxrec={maxrec}")
        elif status == FetchStatus.OK and len(records) == 0:
            status = FetchStatus.EMPTY_VERIFIED

        payload = SurveyPayload(
            survey_name=survey_name,
            candidate_id=candidate_id,
            status=status,
            row_count=len(records),
            maxrec=maxrec,
            query_sha256=query_sha,
            records=records,
            warnings=warnings,
        )
        self._write_cached_payload(cache_file, payload)
        return payload

    async def query_gator(
        self,
        survey_name: str,
        host: str,
        endpoint: str,
        params: dict[str, Any],
        *,
        candidate_id: str,
        maxrec: int,
        timeout_s: float | None = None,
    ) -> SurveyPayload:
        """Execute a rate-limited, cached IRSA Gator cone query with MAXREC truncation guard."""
        req_params = dict(params)
        req_params.setdefault("outfmt", "3")
        return await self.query_scs(
            survey_name,
            host,
            endpoint,
            req_params,
            candidate_id=candidate_id,
            maxrec=maxrec,
            timeout_s=timeout_s,
            cache_kind="gator",
        )

    async def query_scs(
        self,
        survey_name: str,
        host: str,
        endpoint: str,
        params: dict[str, Any],
        *,
        candidate_id: str,
        maxrec: int,
        timeout_s: float | None = None,
        cache_kind: str = "scs",
    ) -> SurveyPayload:
        """Execute a rate-limited, cached Simple Cone Search GET query with MAXREC guard."""
        query_sha = self._query_hash(
            {"kind": cache_kind, "endpoint": endpoint, "params": params, "maxrec": maxrec}
        )
        cache_file = self._cache_path(query_sha, ".json")
        cached = self._read_cached_payload(
            cache_file, candidate_id=candidate_id, survey_name=survey_name
        )
        if cached is not None:
            return cached

        eff_timeout = self.timeout_s if timeout_s is None else timeout_s
        cookies = self._host_cookies.get(host)

        async def _call() -> tuple[FetchStatus, list[dict[str, Any]]]:
            if isinstance(self.archive_client, HttpxArchiveClient):
                return await self.archive_client.query_scs(
                    endpoint,
                    params,
                    maxrec=maxrec,
                    timeout_s=eff_timeout,
                    cookies=cookies,
                )
            b_status, raw = await self.archive_client.fetch_bytes(
                endpoint,
                params=params,
                timeout_s=eff_timeout,
            )
            if b_status == FetchStatus.OK and raw:
                return parse_tabular_text(
                    raw.decode("utf-8", errors="replace"),
                    maxrec=maxrec,
                )
            return b_status, []

        status, records = await self._run_with_retry(
            host, _call, (FetchStatus.TIMEOUT_UNVERIFIED, [])
        )

        warnings: list[str] = []
        if status == FetchStatus.TRUNCATED_ABORT or len(records) >= maxrec:
            status = FetchStatus.TRUNCATED_ABORT
            warnings.append(
                f"{cache_kind}_truncated_abort:row_count={len(records)}>=maxrec={maxrec}"
            )
        elif status == FetchStatus.OK and len(records) == 0:
            status = FetchStatus.EMPTY_VERIFIED

        payload = SurveyPayload(
            survey_name=survey_name,
            candidate_id=candidate_id,
            status=status,
            row_count=len(records),
            maxrec=maxrec,
            query_sha256=query_sha,
            records=records,
            warnings=warnings,
        )
        self._write_cached_payload(cache_file, payload)
        return payload

    async def query_tap_upload(
        self,
        survey_name: str,
        host: str,
        endpoint: str,
        adql: str,
        *,
        candidate_id: str,
        upload_name: str,
        upload_votable: str | bytes,
        maxrec: int,
        timeout_s: float | None = None,
        async_mode: bool = True,
        cleanup_job: bool = True,
        poll_interval_s: float = 0.5,
    ) -> SurveyPayload:
        """Execute a bounded-concurrency ``TAP_UPLOAD`` query with MAXREC guard and job cleanup."""
        votable_bytes = (
            upload_votable.encode("utf-8") if isinstance(upload_votable, str) else upload_votable
        )
        upload_sha = hashlib.sha256(votable_bytes).hexdigest()
        query_sha = self._query_hash(
            {
                "kind": "tap_upload",
                "endpoint": endpoint,
                "adql": adql,
                "upload_name": upload_name,
                "upload_sha256": upload_sha,
                "maxrec": maxrec,
                "async_mode": async_mode,
            }
        )
        cache_file = self._cache_path(query_sha, ".json")
        cached = self._read_cached_payload(
            cache_file, candidate_id=candidate_id, survey_name=survey_name
        )
        if cached is not None:
            return cached

        eff_timeout = self.timeout_s if timeout_s is None else timeout_s
        cookies = self._host_cookies.get(host)

        async def _call() -> tuple[FetchStatus, list[dict[str, Any]]]:
            if isinstance(self.archive_client, HttpxArchiveClient):
                return await self.archive_client.query_tap_upload(
                    endpoint,
                    adql,
                    upload_name=upload_name,
                    upload_votable=votable_bytes,
                    maxrec=maxrec,
                    timeout_s=eff_timeout,
                    cookies=cookies,
                    async_mode=async_mode,
                    cleanup_job=cleanup_job,
                    poll_interval_s=poll_interval_s,
                )
            return await self.archive_client.query_tap(
                endpoint,
                adql,
                maxrec=maxrec,
                timeout_s=eff_timeout,
            )

        status, records = await self._run_with_retry(
            host, _call, (FetchStatus.TIMEOUT_UNVERIFIED, [])
        )

        warnings: list[str] = []
        if status == FetchStatus.TRUNCATED_ABORT or len(records) >= maxrec:
            status = FetchStatus.TRUNCATED_ABORT
            warnings.append(f"tap_truncated_abort:row_count={len(records)}>=maxrec={maxrec}")
        elif status == FetchStatus.OK and len(records) == 0:
            status = FetchStatus.EMPTY_VERIFIED

        payload = SurveyPayload(
            survey_name=survey_name,
            candidate_id=candidate_id,
            status=status,
            row_count=len(records),
            maxrec=maxrec,
            query_sha256=query_sha,
            records=records,
            warnings=warnings,
        )
        self._write_cached_payload(cache_file, payload)
        return payload

    @staticmethod
    def _is_out_of_footprint_text(data: bytes) -> bool:
        snippet = data[:4096].decode("utf-8", errors="ignore").lower()
        return any(hint in snippet for hint in OUT_OF_FOOTPRINT_HINTS)

    async def fetch_cutout(
        self,
        survey_name: str,
        host: str,
        url: str,
        *,
        candidate_id: str,
        artifact_name: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
        require_fits: bool = False,
    ) -> SurveyPayload:
        """Fetch a rate-limited binary cutout artifact into the bounded LRU cache."""
        query_sha = self._query_hash(
            {
                "kind": "cutout",
                "url": url,
                "params": params or {},
                "artifact_name": artifact_name,
            }
        )
        blob_file = self._cache_path(query_sha, ".bin")
        if blob_file.exists():
            cached_valid = has_fits_magic(blob_file) if require_fits else True
            if not cached_valid:
                self._unlink_cache_file(blob_file)
            if cached_valid:
                self._touch(blob_file)
                return SurveyPayload(
                    survey_name=survey_name,
                    candidate_id=candidate_id,
                    status=FetchStatus.OK,
                    row_count=1,
                    query_sha256=query_sha,
                    artifacts={artifact_name: str(blob_file)},
                )

        eff_timeout = self.timeout_s if timeout_s is None else timeout_s
        cookies = self._host_cookies.get(host)

        async def _call() -> tuple[FetchStatus, bytes]:
            if isinstance(self.archive_client, HttpxArchiveClient):
                return await self.archive_client.fetch_bytes(
                    url,
                    params=params,
                    headers=headers,
                    cookies=cookies,
                    timeout_s=eff_timeout,
                )
            return await self.archive_client.fetch_bytes(
                url,
                params=params,
                timeout_s=eff_timeout,
            )

        status, data = await self._run_with_retry(
            host, _call, (FetchStatus.TIMEOUT_UNVERIFIED, b"")
        )

        artifacts: dict[str, str] = {}
        warnings: list[str] = []
        if status == FetchStatus.OK and data:
            if require_fits and not has_fits_magic(data):
                if self._is_out_of_footprint_text(data):
                    status = FetchStatus.EMPTY_VERIFIED
                    warnings.append(f"{survey_name}:out_of_footprint_non_fits")
                else:
                    status = FetchStatus.CLIENT_ERROR
                    warnings.append(f"{survey_name}:invalid_fits_magic")
            else:
                self._write_cache_bytes(blob_file, data)
                artifacts[artifact_name] = str(blob_file)
        elif status == FetchStatus.OK and not data:
            status = FetchStatus.EMPTY_VERIFIED
        return SurveyPayload(
            survey_name=survey_name,
            candidate_id=candidate_id,
            status=status,
            row_count=1 if artifacts else 0,
            query_sha256=query_sha,
            artifacts=artifacts,
            warnings=warnings,
        )

    async def fetch_bytes_raw(
        self,
        host: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> tuple[FetchStatus, bytes]:
        """Fetch raw bytes under per-host semaphore, lease, and retry without caching."""
        eff_timeout = self.timeout_s if timeout_s is None else timeout_s
        cookies = self._host_cookies.get(host)

        async def _call() -> tuple[FetchStatus, bytes]:
            if isinstance(self.archive_client, HttpxArchiveClient):
                return await self.archive_client.fetch_bytes(
                    url,
                    params=params,
                    headers=headers,
                    cookies=cookies,
                    timeout_s=eff_timeout,
                )
            return await self.archive_client.fetch_bytes(
                url,
                params=params,
                timeout_s=eff_timeout,
            )

        return await self._run_with_retry(host, _call, (FetchStatus.TIMEOUT_UNVERIFIED, b""))

    def lookup_cached_cutout(
        self, key_parts: dict[str, Any], *, require_fits: bool = True
    ) -> tuple[str, Path | None]:
        """Look up a previously stored binary cutout in the LRU disk cache."""
        query_sha = self._query_hash(key_parts)
        blob_file = self._cache_path(query_sha, ".bin")
        if blob_file.exists():
            cached_valid = has_fits_magic(blob_file) if require_fits else True
            if not cached_valid:
                self._unlink_cache_file(blob_file)
                return query_sha, None
            self._touch(blob_file)
            return query_sha, blob_file
        return query_sha, None

    def store_cached_cutout(self, query_sha: str, data: bytes) -> Path:
        """Persist validated cutout bytes into the bounded O(1)-tracked LRU disk cache."""
        blob_file = self._cache_path(query_sha, ".bin")
        self._write_cache_bytes(blob_file, data)
        return blob_file

    async def fetch_json(
        self,
        survey_name: str,
        host: str,
        url: str,
        *,
        candidate_id: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
        maxrec: int | None = None,
    ) -> SurveyPayload:
        """Fetch a rate-limited JSON REST endpoint into the bounded LRU cache."""
        query_sha = self._query_hash(
            {"kind": "json", "url": url, "params": params or {}, "maxrec": maxrec}
        )
        cache_file = self._cache_path(query_sha, ".json")
        cached = self._read_cached_payload(
            cache_file, candidate_id=candidate_id, survey_name=survey_name
        )
        if cached is not None:
            return cached

        eff_timeout = self.timeout_s if timeout_s is None else timeout_s
        cookies = self._host_cookies.get(host)

        async def _call() -> tuple[FetchStatus, Any]:
            if isinstance(self.archive_client, HttpxArchiveClient):
                return await self.archive_client.fetch_json(
                    url,
                    params=params,
                    headers=headers,
                    cookies=cookies,
                    timeout_s=eff_timeout,
                )
            b_status, data = await self.archive_client.fetch_bytes(
                url,
                params=params,
                timeout_s=eff_timeout,
            )
            if b_status == FetchStatus.OK and data:
                try:
                    return b_status, json.loads(data.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return FetchStatus.TIMEOUT_UNVERIFIED, None
            return b_status, None

        status, raw_json = await self._run_with_retry(
            host, _call, (FetchStatus.TIMEOUT_UNVERIFIED, None)
        )

        records: list[dict[str, Any]] = []
        if status == FetchStatus.OK:
            if isinstance(raw_json, list):
                records = [dict(r) if isinstance(r, dict) else {"value": r} for r in raw_json]
            elif isinstance(raw_json, dict):
                records = [raw_json]
            elif raw_json is None:
                status = FetchStatus.EMPTY_VERIFIED

        warnings: list[str] = []
        if maxrec is not None and len(records) >= maxrec:
            status = FetchStatus.TRUNCATED_ABORT
            warnings.append(f"json_truncated_abort:row_count={len(records)}>=maxrec={maxrec}")
        elif status == FetchStatus.OK and not records:
            status = FetchStatus.EMPTY_VERIFIED

        payload = SurveyPayload(
            survey_name=survey_name,
            candidate_id=candidate_id,
            status=status,
            row_count=len(records),
            maxrec=maxrec,
            query_sha256=query_sha,
            records=records,
            warnings=warnings,
        )
        self._write_cached_payload(cache_file, payload)
        return payload
