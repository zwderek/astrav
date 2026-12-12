# Writing a Survey or Falsifier Plugin

ASTRA-V discovers built-in and third-party extensions through three standard PEP 621 `entry_points` groups without modifying core orchestration.

## 1. Survey Plugins (`astrav.surveys`)

A `SurveyPlugin` receives a `CandidateRecord` and a core-managed `SurveyClientProtocol` (which enforces `RateLimitLease`, retries, SHA-256 disk caching, and `row_count < MAXREC` truncation checks) and returns an immutable `SurveyPayload`:

```toml
[project.entry-points."astrav.surveys"]
lotss_dr3 = "astrav_lofar.plugin:LotssDr3SurveyPlugin"
```

Plugins never construct raw `httpx` clients or write directly to `ArtifactStore`.

## 2. Plane B Falsifier Plugins (`astrav.falsifiers`)

A `FalsifierPlugin` implements deterministic offline physics (`network_required = False`) and exposes a `to_tool_spec() -> ToolSpec` method:

```toml
[project.entry-points."astrav.falsifiers"]
custom_psf_check = "astrav_psf.plugin:CustomPsfFalsifier"
```

Every discovered `FalsifierPlugin` is automatically registered into `OFFLINE_GUARDRAIL_TOOLS`, making it available to `astrav-sandbox`, stage-filtered Pydantic AI agents, and `astrav-mcp`. Any plugin declaring `network_required=True` in Plane B is rejected at load time.

## 3. Candidate Source Plugins (`astrav.sources`)

A `SourcePlugin` yields validated `CandidateRecord` items from a pre-registered table or catalog query:

```toml
[project.entry-points."astrav.sources"]
custom_catalog = "astrav_catalog.source:CustomCatalogSource"
```
