"""Pydantic AI V2 implementation of ``astrav.core.ports.AgentRunner``."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Literal

from pydantic_ai import Agent, ModelRetry, UsageLimits
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModelSettings
from pydantic_ai.settings import ModelSettings

from astrav.agents.cost import build_usage_limits, extract_turn_usage
from astrav.agents.prompts import (
    TIER2A_CLEARANCE_PROMPT,
    TIER2B_DOSSIER_PROMPT,
    TIER3_REFEREE_PROMPT,
    render_tier2a_user_prompt,
    render_tier2b_user_prompt,
    render_tier3_user_prompt,
)
from astrav.agents.tools import build_pydantic_tools
from astrav.core.schemas import (
    ClearanceResult,
    EvidencePacket,
    ForensicDossier,
    PipelineStage,
    RefereeVerdict,
    TurnUsage,
    VerdictCode,
    VerifiedRefereeHandoff,
)
from astrav.core.settings import AgentSettings
from astrav.core.tools import ToolSpec

SUPPORTED_V2_PREFIXES: tuple[str, ...] = (
    "google:",
    "google-cloud:",
    "anthropic:",
    "openai-chat:",
)

UsageCallback = Callable[[str, str, int, TurnUsage], None]


def validate_v2_model_name(model: str | Model) -> str:
    """Validate string model names use Pydantic AI V2 provider prefixes."""
    if not isinstance(model, str):
        return getattr(model, "model_name", type(model).__name__)
    if not model.startswith(SUPPORTED_V2_PREFIXES):
        msg = (
            f"Unsupported model prefix {model!r}; expected one of {SUPPORTED_V2_PREFIXES} "
            "(never use legacy 'google-gla:' or bare 'openai:')."
        )
        raise ValueError(msg)
    return model


def _model_settings_for(
    model: str | Model,
    *,
    cache_ttl: Literal["5m"] = "5m",
) -> ModelSettings:
    """Build provider-appropriate settings: Anthropic 5m static cache, Gemini implicit cache."""
    if isinstance(model, str) and model.startswith("anthropic:"):
        return AnthropicModelSettings(
            anthropic_cache_instructions=cache_ttl,
            anthropic_cache_tool_definitions=cache_ttl,
            temperature=0.0,
        )
    # Gemini uses implicit caching ONLY (zero explicit cachedContents); OpenAI-chat uses temp=0.0.
    return ModelSettings(temperature=0.0)


def _validate_clearance_citations(result: ClearanceResult) -> ClearanceResult:
    if result.is_cleared_known_mimic and not result.citations:
        raise ModelRetry(
            "is_cleared_known_mimic=True requires at least one provenance citation in citations."
        )
    return result


def _validate_referee_citations(result: RefereeVerdict) -> RefereeVerdict:
    requires_citations = result.verdict in (
        VerdictCode.ESCALATE_TIER4,
        VerdictCode.KNOWN_MIMIC,
        VerdictCode.INSTRUMENTAL_ARTIFACT,
    )
    if requires_citations and not result.citations:
        raise ModelRetry(
            f"Verdict {result.verdict.value} requires at least one concrete provenance citation."
        )
    return result


class PydanticAIAgentRunner:
    """Bounded Pydantic AI V2 runner implementing ``astrav.core.ports.AgentRunner``."""

    def __init__(
        self,
        *,
        settings: AgentSettings | None = None,
        tier2a_model: str | Model | None = None,
        tier2b_model: str | Model | None = None,
        tier3_model: str | Model | None = None,
        tool_specs: dict[str, ToolSpec] | None = None,
        usage_limits: UsageLimits | None = None,
        usage_callback: UsageCallback | None = None,
        output_retries: int = 1,
    ) -> None:
        self.settings = settings or AgentSettings()
        self.tier2a_model: str | Model = tier2a_model or self.settings.tier2a_model
        self.tier2b_model: str | Model = tier2b_model or self.settings.tier2b_model
        self.tier3_model: str | Model = tier3_model or self.settings.tier3_model

        self._tier2a_model_id = validate_v2_model_name(self.tier2a_model)
        self._tier2b_model_id = validate_v2_model_name(self.tier2b_model)
        self._tier3_model_id = validate_v2_model_name(self.tier3_model)

        self.usage_limits = usage_limits or build_usage_limits(self.settings)
        self.usage_callback = usage_callback
        self.tool_specs = dict(tool_specs or {})

        tier2_tools = build_pydantic_tools(self.tool_specs, allow_network=True)
        # Architectural invariant: Tier-3 Referee gets offline tools ONLY (zero network fetchers).
        tier3_tools = build_pydantic_tools(self.tool_specs, allow_network=False)
        self.tier3_tool_names: list[str] = [tool.name for tool in tier3_tools]

        self._tier2a_agent: Agent[None, ClearanceResult] = Agent(
            model=self.tier2a_model,
            output_type=ClearanceResult,
            instructions=TIER2A_CLEARANCE_PROMPT,
            model_settings=_model_settings_for(
                self.tier2a_model, cache_ttl=self.settings.anthropic_cache_ttl
            ),
            tools=build_pydantic_tools(self.tool_specs, allow_network=False),
            retries=output_retries,
            defer_model_check=True,
        )
        self._tier2a_agent.output_validator(_validate_clearance_citations)

        self._tier2b_agent: Agent[None, ForensicDossier] = Agent(
            model=self.tier2b_model,
            output_type=ForensicDossier,
            instructions=TIER2B_DOSSIER_PROMPT,
            model_settings=_model_settings_for(
                self.tier2b_model, cache_ttl=self.settings.anthropic_cache_ttl
            ),
            tools=tier2_tools,
            retries=output_retries,
            defer_model_check=True,
        )

        self._tier3_agent: Agent[None, RefereeVerdict] = Agent(
            model=self.tier3_model,
            output_type=RefereeVerdict,
            instructions=TIER3_REFEREE_PROMPT,
            model_settings=_model_settings_for(
                self.tier3_model, cache_ttl=self.settings.anthropic_cache_ttl
            ),
            tools=tier3_tools,
            retries=output_retries,
            defer_model_check=True,
        )
        self._tier3_agent.output_validator(_validate_referee_citations)

    def _emit_usage(
        self,
        *,
        candidate_id: str,
        stage: PipelineStage,
        attempt: int,
        model_id: str,
        raw_usage: Any,
        latency_ms: float,
    ) -> TurnUsage:
        usage = extract_turn_usage(model_id, raw_usage, latency_ms=latency_ms)
        if self.usage_callback is not None:
            self.usage_callback(candidate_id, stage.value, attempt, usage)
        return usage

    def _limits_for(self, model: str | Model) -> UsageLimits:
        if isinstance(model, str):
            return self.usage_limits
        # Local FunctionModel has no count_tokens() or remote pricing table.
        return UsageLimits(
            request_limit=self.usage_limits.request_limit,
            tool_calls_limit=self.usage_limits.tool_calls_limit,
            input_tokens_limit=self.usage_limits.input_tokens_limit,
            output_tokens_limit=self.usage_limits.output_tokens_limit,
            total_tokens_limit=self.usage_limits.total_tokens_limit,
            cost_limit=None,
            count_tokens_before_request=False,
        )

    async def run_tier2a_clearance(self, packet: EvidencePacket) -> ClearanceResult:
        """Run Tier-2A rapid mimic clearance on a verified Tier-1.5 ``EvidencePacket``."""
        t0 = time.perf_counter()
        result = await self._tier2a_agent.run(
            render_tier2a_user_prompt(packet),
            usage_limits=self._limits_for(self.tier2a_model),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._emit_usage(
            candidate_id=packet.candidate.candidate_id,
            stage=PipelineStage.CLEARANCE,
            attempt=0,
            model_id=self._tier2a_model_id,
            raw_usage=result.usage,
            latency_ms=latency_ms,
        )
        return result.output

    async def run_tier2b_dossier(
        self,
        packet: EvidencePacket,
        *,
        attempt: int,
    ) -> ForensicDossier:
        """Synthesize a Tier-2B ``ForensicDossier`` for deterministic Tier-2.5 auditing."""
        t0 = time.perf_counter()
        result = await self._tier2b_agent.run(
            render_tier2b_user_prompt(packet, attempt=attempt),
            usage_limits=self._limits_for(self.tier2b_model),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._emit_usage(
            candidate_id=packet.candidate.candidate_id,
            stage=PipelineStage.DOSSIER,
            attempt=attempt,
            model_id=self._tier2b_model_id,
            raw_usage=result.usage,
            latency_ms=latency_ms,
        )
        return result.output

    async def run_tier3_referee(self, handoff: VerifiedRefereeHandoff) -> RefereeVerdict:
        """Adjudicate a Tier-2.5 ``VerifiedRefereeHandoff`` with offline tools only."""
        if not isinstance(handoff, VerifiedRefereeHandoff):
            msg = "Tier-3 Referee requires a VerifiedRefereeHandoff minted by Tier-2.5 provenance."
            raise TypeError(msg)
        t0 = time.perf_counter()
        result = await self._tier3_agent.run(
            render_tier3_user_prompt(handoff),
            usage_limits=self._limits_for(self.tier3_model),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._emit_usage(
            candidate_id=handoff.candidate_id,
            stage=PipelineStage.REFEREE,
            attempt=handoff.attempt,
            model_id=self._tier3_model_id,
            raw_usage=result.usage,
            latency_ms=latency_ms,
        )
        return result.output
