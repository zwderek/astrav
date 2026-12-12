"""Zero-RAM OpenTelemetry JSONL span recorder (``runs/<run_id>/traces.jsonl``)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class JsonlSpanWriter:
    """Append-only RFC 8259 JSONL span writer with zero background daemon overhead."""

    def __init__(self, traces_path: str | Path, *, run_id: str) -> None:
        self.traces_path = Path(traces_path)
        self.run_id = run_id
        self.traces_path.parent.mkdir(parents=True, exist_ok=True)

    def write_span(
        self,
        *,
        name: str,
        started_utc: str,
        finished_utc: str,
        duration_ms: float,
        attributes: dict[str, Any] | None = None,
        status: str = "OK",
        trace_id: str | None = None,
        span_id: str | None = None,
    ) -> dict[str, Any]:
        """Append one structured OTel-compatible span record to ``traces.jsonl``."""
        record = {
            "trace_id": trace_id or uuid.uuid4().hex,
            "span_id": span_id or uuid.uuid4().hex[:16],
            "run_id": self.run_id,
            "name": name,
            "status": status,
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "duration_ms": round(duration_ms, 3),
            "attributes": dict(attributes or {}),
        }
        line = json.dumps(record, allow_nan=False, sort_keys=True) + "\n"
        with self.traces_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
        return record

    @contextmanager
    def span(
        self,
        name: str,
        attributes: dict[str, Any] | None = None,
        *,
        trace_id: str | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Time a block and append a span line to ``traces.jsonl`` on exit."""
        attrs = dict(attributes or {})
        started = datetime.now(UTC).isoformat()
        t0 = time.perf_counter()
        status = "OK"
        try:
            yield attrs
        except Exception as exc:
            status = f"ERROR:{type(exc).__name__}"
            attrs["error.message"] = str(exc)
            raise
        finally:
            duration_ms = (time.perf_counter() - t0) * 1000.0
            self.write_span(
                name=name,
                started_utc=started,
                finished_utc=datetime.now(UTC).isoformat(),
                duration_ms=duration_ms,
                attributes=attrs,
                status=status,
                trace_id=trace_id,
            )


def build_otel_jsonl_exporter(traces_path: str | Path) -> Any:
    """Build an OpenTelemetry SDK ``SpanExporter`` writing to JSONL when OTel SDK is installed."""
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    path = Path(traces_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    class _OtelJsonlExporter(SpanExporter):
        def export(self, spans: Any) -> SpanExportResult:
            with path.open("a", encoding="utf-8") as handle:
                for span in spans:
                    if not isinstance(span, ReadableSpan):
                        continue
                    ctx = span.get_span_context()
                    record = {
                        "trace_id": f"{ctx.trace_id:032x}" if ctx else "",
                        "span_id": f"{ctx.span_id:016x}" if ctx else "",
                        "name": span.name,
                        "status": span.status.status_code.name,
                        "start_time_ns": span.start_time,
                        "end_time_ns": span.end_time,
                        "attributes": dict(span.attributes or {}),
                    }
                    handle.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            return None

    return _OtelJsonlExporter()
