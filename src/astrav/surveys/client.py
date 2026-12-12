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
from astrav.surveys.http_archive import HttpxArchiveClient, RetryableArchiveError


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
    ) -> None:
        self.archive_client: ArchiveClient = archive_client or HttpxArchiveClient()
        self.rate_limit_lease: RateLimitLease | None = rate_limit_lease
        self.cache_dir = Path(cache_dir)
        self.cache_max_bytes = cache_max_bytes
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    @staticmethod
    def _query_hash(parts: dict[str, Any]) -> str:
        canonical = json.dumps(parts, allow_nan=False, sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str, suffix: str) -> Path:
        return self.cache_dir / f"{key}{suffix}"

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
    ) -> SurveyPayload:
        """Execute a rate-limited, cached TAP query with Anti-Denario MAXREC truncation abort."""
        query_sha = self._query_hash(
            {"kind": "tap", "endpoint": endpoint, "adql": adql, "maxrec": maxrec}
        )
        cache_file = self._cache_path(query_sha, ".json")
        if cache_file.exists():
            self._touch(cache_file)
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached["candidate_id"] = candidate_id
            cached["survey_name"] = survey_name
            return SurveyPayload.model_validate(cached)

        status = FetchStatus.TIMEOUT_UNVERIFIED
        records: list[dict[str, Any]] = []
        async with self._acquire_lease(host):
            retrying = AsyncRetrying(
                stop=stop_after_attempt(max(1, self.max_retries + 1)),
                wait=wait_exponential(multiplier=0.05, min=0.05, max=2.0),
                retry=retry_if_exception_type(RetryableArchiveError),
                reraise=True,
            )
            async for attempt in retrying:
                with attempt:
                    try:
                        status, records = await self.archive_client.query_tap(
                            endpoint,
                            adql,
                            maxrec=maxrec,
                            timeout_s=self.timeout_s,
                        )
                    except RetryableArchiveError as exc:
                        if exc.retry_after_s:
                            await asyncio.sleep(min(exc.retry_after_s, 2.0))
                        raise

        # Enforce strict Anti-Denario MAXREC truncation guard regardless of transport status.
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
    ) -> SurveyPayload:
        """Fetch a rate-limited binary cutout artifact into the bounded LRU cache."""
        query_sha = self._query_hash({"kind": "cutout", "url": url, "artifact_name": artifact_name})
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

        status = FetchStatus.TIMEOUT_UNVERIFIED
        data = b""
        async with self._acquire_lease(host):
            retrying = AsyncRetrying(
                stop=stop_after_attempt(max(1, self.max_retries + 1)),
                wait=wait_exponential(multiplier=0.05, min=0.05, max=2.0),
                retry=retry_if_exception_type(RetryableArchiveError),
                reraise=True,
            )
            async for attempt in retrying:
                with attempt:
                    try:
                        status, data = await self.archive_client.fetch_bytes(
                            url,
                            timeout_s=self.timeout_s,
                        )
                    except RetryableArchiveError as exc:
                        if exc.retry_after_s:
                            await asyncio.sleep(min(exc.retry_after_s, 2.0))
                        raise

        artifacts: dict[str, str] = {}
        if status == FetchStatus.OK and data:
            blob_file.parent.mkdir(parents=True, exist_ok=True)
            blob_file.write_bytes(data)
            self.prune_cache()
            artifacts[artifact_name] = str(blob_file)
        return SurveyPayload(
            survey_name=survey_name,
            candidate_id=candidate_id,
            status=status,
            row_count=1 if artifacts else 0,
            query_sha256=query_sha,
            artifacts=artifacts,
        )
