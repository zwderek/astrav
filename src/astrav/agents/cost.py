"""Pydantic AI V2 UsageLimits builder and synchronous fallback USD pricing."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic_ai import UsageLimits

from astrav.core.schemas import TurnUsage
from astrav.core.settings import AgentSettings

FALLBACK_PRICES_PER_1M: dict[str, tuple[Decimal, Decimal, Decimal]] = {
    "gemini-2.5-flash": (Decimal("0.15"), Decimal("0.0375"), Decimal("0.60")),
    "gemini-3-flash": (Decimal("0.20"), Decimal("0.05"), Decimal("0.80")),
    "gemini-4-flash": (Decimal("0.20"), Decimal("0.05"), Decimal("0.80")),
    "claude-sonnet-4-6": (Decimal("3.00"), Decimal("0.30"), Decimal("15.00")),
    "claude-sonnet-4": (Decimal("3.00"), Decimal("0.30"), Decimal("15.00")),
    "function": (Decimal("0.00"), Decimal("0.00"), Decimal("0.00")),
    "deterministic": (Decimal("0.00"), Decimal("0.00"), Decimal("0.00")),
}
_DEFAULT_RATES = (Decimal("1.00"), Decimal("0.10"), Decimal("5.00"))
_ONE_MILLION = Decimal("1000000")


def build_usage_limits(settings: AgentSettings | None = None) -> UsageLimits:
    """Construct Pydantic AI V2 ``UsageLimits`` matching ASTRA-V financial guardrails."""
    cfg = settings or AgentSettings()
    return UsageLimits(
        request_limit=cfg.request_limit,
        tool_calls_limit=cfg.tool_calls_limit,
        output_tokens_limit=cfg.output_tokens_limit,
        cost_limit=cfg.per_candidate_cost_limit_usd,
        count_tokens_before_request=True,
    )


def estimate_cost_usd(
    *,
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> tuple[Decimal, str]:
    """Price token usage via ``genai-prices`` with deterministic local fallback table."""
    normalized = model_id.split(":", 1)[-1]
    try:
        from genai_prices import Usage, calc_price

        price_res = calc_price(
            Usage(
                input_tokens=input_tokens,
                cache_read_tokens=cached_input_tokens,
                output_tokens=output_tokens,
            ),
            model_ref=normalized,
        )
        total = Decimal(str(price_res.total_price))
        if total >= Decimal("0"):
            return total, "genai-prices"
    except (ImportError, LookupError, ValueError, TypeError, AttributeError):
        pass

    lower = model_id.lower()
    rates = _DEFAULT_RATES
    for needle, candidate in FALLBACK_PRICES_PER_1M.items():
        if needle in lower:
            rates = candidate
            break
    in_rate, cached_rate, out_rate = rates
    uncached = max(0, input_tokens - cached_input_tokens)
    cost = (
        (Decimal(uncached) * in_rate)
        + (Decimal(cached_input_tokens) * cached_rate)
        + (Decimal(output_tokens) * out_rate)
    ) / _ONE_MILLION
    return cost.quantize(Decimal("0.00000001")), "fallback_table"


def extract_turn_usage(model_id: str, raw_usage: Any, *, latency_ms: float) -> TurnUsage:
    """Convert a Pydantic AI ``RunUsage`` object into a canonical ``TurnUsage`` record."""
    input_tokens = int(getattr(raw_usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(raw_usage, "output_tokens", 0) or 0)
    cached_tokens = int(getattr(raw_usage, "cache_read_tokens", 0) or 0)
    details = getattr(raw_usage, "details", None) or {}
    reasoning_tokens = int(details.get("reasoning_tokens", 0) or 0)

    raw_cost = getattr(raw_usage, "cost", None)
    if raw_cost is not None:
        cost_usd = Decimal(str(raw_cost))
        cost_source = "provider"
    else:
        cost_usd, cost_source = estimate_cost_usd(
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_tokens,
        )

    cache_hit_ratio = (cached_tokens / input_tokens) if input_tokens > 0 else 0.0
    return TurnUsage(
        model_id=model_id,
        input_tokens=input_tokens,
        cached_input_tokens=cached_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        cost_usd=max(Decimal("0"), cost_usd),
        cost_source=cost_source,
        cache_hit_ratio=min(1.0, max(0.0, cache_hit_ratio)),
        latency_ms=max(0.0, latency_ms),
    )
