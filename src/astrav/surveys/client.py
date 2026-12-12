"""Core-managed ``SurveyClient`` enforcing leases, retries, LRU disk cache, and MAXREC guard."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any

from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from astrav.core.ports import ArchiveClient, RateLimitLease
from astrav.core.schemas import FetchStatus, SurveyPayload
from astrav.surveys.http_archive import (
    HttpxArchiveClient,
    RetryableArchiveError,
    parse_tabular_text,
)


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
    ) -> None:
        self.archive_client: ArchiveClient = archive_client or HttpxArchiveClient()
        self.rate_limit_lease: RateLimitLease | None = rate_limit_lease
        self.cache_dir = Path(cache_dir)
        self.cache_max_bytes = cache_max_bytes
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.max_concurrent_jobs_per_host = max(1, max_concurrent_jobs_per_host)
        self._host_cookies: dict[str, dict[str, str]] = {}
        self._host_semaphores: dict[str, asyncio.Semaphore] = {}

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
        async with self._acquire_lease(host):
            status, cookies = await self.archive_client.login_form(
                login_url,
                data={"username": username, "password": password},
                timeout_s=eff_timeout,
            )
        if status == FetchStatus.OK:
            self._host_cookies[host] = cookies
        return status

    def prune_cache(self, max_bytes: int | None = None) -> int:
        """Evict oldest cached entries (LRU by mtime) until total size <= ``max_bytes``."""
        if not self.cache_dir.exists():
            return 0
        limit = self.cache_max_bytes if max_bytes is None else max_bytes
        files = [p for p in self.cache_dir.rglob("*") if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        removed = 0
        for path in files:
            if total <= limit:
                break
            size = path.stat().st_size
            path.unlink(missing_ok=True)
            total -= size
            removed += 1
        return removed

    def _touch(self, path: Path) -> None:
        now = time.time()
        os.utime(path, (now, now))

    def _acquire_lease(self, host: str) -> AbstractAsyncContextManager[str]:
        if self.rate_limit_lease is not None:
            return self.rate_limit_lease.acquire(host, ttl_s=self.timeout_s)
        return _noop_lease(host)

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
        if cache_file.exists():
            self._touch(cache_file)
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached["candidate_id"] = candidate_id
            cached["survey_name"] = survey_name
            return SurveyPayload.model_validate(cached)

        eff_timeout = self.timeout_s if timeout_s is None else timeout_s
        cookies = self._host_cookies.get(host)
        status = FetchStatus.TIMEOUT_UNVERIFIED
        records: list[dict[str, Any]] = []
        async with self._host_semaphore(host), self._acquire_lease(host):
            retrying = AsyncRetrying(
                stop=stop_after_attempt(max(1, self.max_retries + 1)),
                wait=wait_exponential(multiplier=0.05, min=0.05, max=2.0),
                retry=retry_if_exception_type(RetryableArchiveError),
                reraise=True,
            )
            try:
                async for attempt in retrying:
                    with attempt:
                        try:
                            if isinstance(self.archive_client, HttpxArchiveClient):
                                status, records = await self.archive_client.query_tap(
                                    endpoint,
                                    adql,
                                    maxrec=maxrec,
                                    timeout_s=eff_timeout,
                                    headers=headers,
                                    cookies=cookies,
                                    tap_format=tap_format,
                                )
                            else:
                                status, records = await self.archive_client.query_tap(
                                    endpoint,
                                    adql,
                                    maxrec=maxrec,
                                    timeout_s=eff_timeout,
                                )
                        except RetryableArchiveError as exc:
                            if exc.retry_after_s:
                                await asyncio.sleep(min(exc.retry_after_s, 2.0))
                            raise
            except RetryableArchiveError:
                status = FetchStatus.TIMEOUT_UNVERIFIED
                records = []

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
        if status in (FetchStatus.OK, FetchStatus.EMPTY_VERIFIED):
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(payload.to_strict_json(), encoding="utf-8")
            self.prune_cache()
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
        query_sha = self._query_hash(
            {"kind": "gator", "endpoint": endpoint, "params": params, "maxrec": maxrec}
        )
        cache_file = self._cache_path(query_sha, ".json")
        if cache_file.exists():
            self._touch(cache_file)
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached["candidate_id"] = candidate_id
            cached["survey_name"] = survey_name
            return SurveyPayload.model_validate(cached)

        eff_timeout = self.timeout_s if timeout_s is None else timeout_s
        cookies = self._host_cookies.get(host)
        status = FetchStatus.TIMEOUT_UNVERIFIED
        records: list[dict[str, Any]] = []
        async with self._host_semaphore(host), self._acquire_lease(host):
            retrying = AsyncRetrying(
                stop=stop_after_attempt(max(1, self.max_retries + 1)),
                wait=wait_exponential(multiplier=0.05, min=0.05, max=2.0),
                retry=retry_if_exception_type(RetryableArchiveError),
                reraise=True,
            )
            try:
                async for attempt in retrying:
                    with attempt:
                        try:
                            if isinstance(self.archive_client, HttpxArchiveClient):
                                status, records = await self.archive_client.query_gator(
                                    endpoint,
                                    params,
                                    maxrec=maxrec,
                                    timeout_s=eff_timeout,
                                    cookies=cookies,
                                )
                            else:
                                b_status, raw = await self.archive_client.fetch_bytes(
                                    endpoint,
                                    params=params,
                                    timeout_s=eff_timeout,
                                )
                                if b_status == FetchStatus.OK and raw:
                                    status, records = parse_tabular_text(
                                        raw.decode("utf-8", errors="replace"),
                                        maxrec=maxrec,
                                    )
                                else:
                                    status, records = b_status, []
                        except RetryableArchiveError as exc:
                            if exc.retry_after_s:
                                await asyncio.sleep(min(exc.retry_after_s, 2.0))
                            raise
            except RetryableArchiveError:
                status = FetchStatus.TIMEOUT_UNVERIFIED
                records = []

        warnings: list[str] = []
        if status == FetchStatus.TRUNCATED_ABORT or len(records) >= maxrec:
            status = FetchStatus.TRUNCATED_ABORT
            warnings.append(f"gator_truncated_abort:row_count={len(records)}>=maxrec={maxrec}")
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
        if status in (FetchStatus.OK, FetchStatus.EMPTY_VERIFIED):
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(payload.to_strict_json(), encoding="utf-8")
            self.prune_cache()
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
        poll_interval_s: float = 0.2,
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
        if cache_file.exists():
            self._touch(cache_file)
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached["candidate_id"] = candidate_id
            cached["survey_name"] = survey_name
            return SurveyPayload.model_validate(cached)

        eff_timeout = self.timeout_s if timeout_s is None else timeout_s
        cookies = self._host_cookies.get(host)
        status = FetchStatus.TIMEOUT_UNVERIFIED
        records: list[dict[str, Any]] = []

        async with self._host_semaphore(host), self._acquire_lease(host):
            retrying = AsyncRetrying(
                stop=stop_after_attempt(max(1, self.max_retries + 1)),
                wait=wait_exponential(multiplier=0.05, min=0.05, max=2.0),
                retry=retry_if_exception_type(RetryableArchiveError),
                reraise=True,
            )
            try:
                async for attempt in retrying:
                    with attempt:
                        try:
                            if isinstance(self.archive_client, HttpxArchiveClient):
                                status, records = await self.archive_client.query_tap_upload(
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
                            else:
                                status, records = await self.archive_client.query_tap(
                                    endpoint,
                                    adql,
                                    maxrec=maxrec,
                                    timeout_s=eff_timeout,
                                )
                        except RetryableArchiveError as exc:
                            if exc.retry_after_s:
                                await asyncio.sleep(min(exc.retry_after_s, 2.0))
                            raise
            except RetryableArchiveError:
                status = FetchStatus.TIMEOUT_UNVERIFIED
                records = []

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
        if status in (FetchStatus.OK, FetchStatus.EMPTY_VERIFIED):
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(payload.to_strict_json(), encoding="utf-8")
            self.prune_cache()
        return payload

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
        status = FetchStatus.TIMEOUT_UNVERIFIED
        data = b""
        async with self._host_semaphore(host), self._acquire_lease(host):
            retrying = AsyncRetrying(
                stop=stop_after_attempt(max(1, self.max_retries + 1)),
                wait=wait_exponential(multiplier=0.05, min=0.05, max=2.0),
                retry=retry_if_exception_type(RetryableArchiveError),
                reraise=True,
            )
            try:
                async for attempt in retrying:
                    with attempt:
                        try:
                            if isinstance(self.archive_client, HttpxArchiveClient):
                                status, data = await self.archive_client.fetch_bytes(
                                    url,
                                    params=params,
                                    headers=headers,
                                    cookies=cookies,
                                    timeout_s=eff_timeout,
                                )
                            else:
                                status, data = await self.archive_client.fetch_bytes(
                                    url,
                                    params=params,
                                    timeout_s=eff_timeout,
                                )
                        except RetryableArchiveError as exc:
                            if exc.retry_after_s:
                                await asyncio.sleep(min(exc.retry_after_s, 2.0))
                            raise
            except RetryableArchiveError:
                status = FetchStatus.TIMEOUT_UNVERIFIED
                data = b""

        artifacts: dict[str, str] = {}
        if status == FetchStatus.OK and data:
            blob_file.parent.mkdir(parents=True, exist_ok=True)
            blob_file.write_bytes(data)
            self.prune_cache()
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
        )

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
        query_sha = self._query_hash({"kind": "json", "url": url, "params": params or {}})
        cache_file = self._cache_path(query_sha, ".json")
        if cache_file.exists():
            self._touch(cache_file)
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached["candidate_id"] = candidate_id
            cached["survey_name"] = survey_name
            return SurveyPayload.model_validate(cached)

        eff_timeout = self.timeout_s if timeout_s is None else timeout_s
        cookies = self._host_cookies.get(host)
        status = FetchStatus.TIMEOUT_UNVERIFIED
        raw_json: Any = None
        async with self._host_semaphore(host), self._acquire_lease(host):
            retrying = AsyncRetrying(
                stop=stop_after_attempt(max(1, self.max_retries + 1)),
                wait=wait_exponential(multiplier=0.05, min=0.05, max=2.0),
                retry=retry_if_exception_type(RetryableArchiveError),
                reraise=True,
            )
            try:
                async for attempt in retrying:
                    with attempt:
                        try:
                            if isinstance(self.archive_client, HttpxArchiveClient):
                                status, raw_json = await self.archive_client.fetch_json(
                                    url,
                                    params=params,
                                    headers=headers,
                                    cookies=cookies,
                                    timeout_s=eff_timeout,
                                )
                            else:
                                b_status, data = await self.archive_client.fetch_bytes(
                                    url,
                                    params=params,
                                    timeout_s=eff_timeout,
                                )
                                status = b_status
                                if b_status == FetchStatus.OK and data:
                                    try:
                                        raw_json = json.loads(data.decode("utf-8"))
                                    except (UnicodeDecodeError, json.JSONDecodeError):
                                        status = FetchStatus.TIMEOUT_UNVERIFIED
                                        raw_json = None
                        except RetryableArchiveError as exc:
                            if exc.retry_after_s:
                                await asyncio.sleep(min(exc.retry_after_s, 2.0))
                            raise
            except RetryableArchiveError:
                status = FetchStatus.TIMEOUT_UNVERIFIED
                raw_json = None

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
        if status in (FetchStatus.OK, FetchStatus.EMPTY_VERIFIED):
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(payload.to_strict_json(), encoding="utf-8")
            self.prune_cache()
        return payload
