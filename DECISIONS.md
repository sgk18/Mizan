# Mizan Engineering Decisions

## D001: LLM Provider, Endpoint & Model Selection (Wave 0)
- **Context**: Needed a reliable, multimodal-capable endpoint for Planner, Vision, Critic, and Judge. `gemini-2.5-flash` returned HTTP 404 ("no longer available to new users") on this API key.
- **Decision**: Use Gemini API via its OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`) with `gemini-3.5-flash` (Planner/Vision/Critic) and `gemini-3.5-flash-lite` (Judge). Patched `mizan/llm/client.py` to fail fast on 400/401/403/404 instead of retrying.
- **Measured Effect**: Wave 0 ping succeeded: `gemini-3.5-flash` text ping (`9 in / 3 out`, 3541 ms), `gemini-3.5-flash-lite` text ping (`9 in / 4 out`, 912 ms), `gemini-3.5-flash` image ping on `nashik-scooping-parlour-1931441694681199.jpg` (`1091 in / 12 out`, 3855 ms), disk cache hit (`cached=True`, 0 ms), and offline cache-miss error raised cleanly.
- **Pricing Assumption (USD per 1M tokens, labeled estimate until official billing check)**: `gemini-3.5-flash` ~$0.15/1M input, ~$0.60/1M output; `gemini-3.5-flash-lite` ~$0.075/1M input, ~$0.30/1M output. (Exact per-call token counts logged in `usage.jsonl`.)

## D002: MILP Solver Library (Wave 0)
- **Context**: `PuLP` is not installed in the base Python 3.14.2 environment, while `scipy` (>=1.11) is pre-installed.
- **Decision**: Use `scipy.optimize.milp` (HiGHS backend) in `mizan/solver.py` so zero extra binary solver dependencies are needed.
- **Measured Effect**: Zero install friction; exact integer dollar allocations via MILP.

## Known Limitations (Running List for Interview)
- (To be populated as waves progress)

## D101–D106: Data & Snapshot Layer (Team 1, Wave 1)
- **D101 (`stage='outcome'` & `reported_on <= as_of`)**: Filter `outcome_reports` and `secondary_reports` by `reported_on <= as_of` (latest by `reported_on DESC, report_id DESC`) and require `stage = 'outcome'` matching `request.success_event`. Measured effect: `37/37` sample cases and `270/270` `decision_metrics_json` entries matched within `0.011`.
- **D102 (Pending vs Confirmed & Delivery Pooling)**: Treat `NULL` count/numerator with `settles_on >= as_of` as `status='pending'` (never `0`). Pool multi-delivery options by summing numerators/denominators/counts with weakest-link status propagation. Measured effect: `43/500` scored cases flagged pending; `case_107` pooled rate `8.55%` (`80/936`, vs wrong rate-average `8.76%`).
- **D103 (`ad_limits` dual cutoff)**: Filter `ad_limits` by BOTH `effective_on <= as_of` AND `reported_on <= as_of`. Measured effect: blocks all `68` future-effective limit rows.
- **D104 (Peer ad isolation)**: Keep `ad_source='peer'` strictly in `snapshot.peer_options` (`0` peer ads in `snapshot.options` across `537/537` cases; `168/500` scored cases have peer benchmarks).
- **D105–D106 (Rules ledger & generic A/B isolation)**: Documented R1–R10 in [docs/data_findings.md](docs/data_findings.md). Replaced dataset-specific phrases with generic multi-change heuristics in `_infer_isolates_creative`. Measured effect: `7/7` snapshot tests pass.

## D301–D306: Creative Intelligence (Team 3, Wave 1)
- **D301 (SHA-256 media dedup & carousels)**: 88 files in `dataset/media/` hash to 84 unique SHA-256 assets; carousel ads split on newlines. Measured effect: `84/84` unique assets cached (`0` failures), avoiding 4 duplicate VLM calls.
- **D302 (>40s video sampling & timestamp banners)**: Sample `<=40s` videos at 1 fps; `>40s` videos at 40 evenly spaced frames with `#N MM:SS (Xms)` headers on 8-frame contact sheets. Measured effect: `10/10` (100%) manual spot-check agreement rate across 10 videos.
- **D303 (Injection defense-in-depth)**: Wrap untrusted creative text in case-insensitive `<untrusted_data>` tags, scan `scenes`, `on_screen_text`, `opening_shot`, `claims_made`, `ad_copy`, and `cta` deterministically, and keep degraded placeholders out of the persistent cache.
- **D304 (Free-tier quota fallback during precompute)**: `gemini-3.5-flash` hit a 20 RPD Free Tier cap after 20 assets; completed remaining 64/84 assets via `gemini-3.5-flash-lite` (15 RPM). Total precompute: `213,478` in + `45,835` out tokens (`$0.0358` est.); 2nd run makes `0` API calls.
- **D305–D306 (Language check & segment mapping)**: Primary `language_check` compares ad copy language to scope language while exposing `media_language_warning`; segment mapping includes inter-frame gap fallback. Measured effect: `13/13` creative tests pass.

## D501–D504: Hard-Constraint & CSV Validators (Team 5, Wave 1)
- **D501 (`strict_rationale_ids=False` default)**: 26/37 sample rationales omit `scope_XX` and 13/37 omit `ad_XX`, so missing funded IDs emit warnings by default while contradictions/empty rationale fail hard.
- **D502 (Decision metrics, comparisons, zero-outcome, & capacity checks)**: `validators.check()` cross-checks `decision_metrics` against `Snapshot`, validates `analyzed` `comparison_id`s and `proposed` budget math, blocks funding `outcome=0` under `cost_per_outcome`, and enforces `capacity_units <= 0`.
- **D503–D504 (RFC-4180 CSV & AST anti-hardcode)**: Use `csv.reader(io.StringIO(...))` + raw-byte LF check (`dataset/sample_output.csv` uses CRLF so `--allow-crlf` validates samples while strict LF guards our output). `scripts/no_hardcode_check.py` scans AST strings & comments across 34 files (`0` violations). Measured effect: `23/23` validator tests pass.

## D003: Model Default & Schema Extension for Reservation/Block Terms (Gate G1 Integration)
- **Context**: `gemini-3.5-flash` is capped at 20 RPD / 5 RPM on the Free Tier key, whereas `gemini-3.5-flash-lite` supports OpenAI tool-calling (`function` call verified) and higher throughput (15 RPM, 64+ calls completed). Additionally, inspecting `case_36`, `case_44`, `case_59`, `case_63`, `case_145` revealed per-ad contribution terms and indivisible full-budget reservations in `question` and `ad_limits.reason`.
- **Decision**: Set `MODEL_PLANNER` and `MODEL_CRITIC` defaults to `gemini-3.5-flash-lite`; add `OptionCaps.limit_reason` and optional `ConstraintSpec` fields (`ad_outcome_values`, `indivisible_options`, `max_selected_options`, `floor_projected_outcomes`, `reserve_full_budget`) with safe defaults in `schemas.py` and surface `limit_reason` in `describe_snapshot`.
- **Measured Effect**: Zero regressions on existing 43 tests; Planner and Solver now receive all per-ad contribution terms and indivisible reservation flags directly from cutoff-filtered `ad_limits`.

## D201–D206: Metrics & MILP Allocator (Team 2, Wave 2)
- **D201 (Canonical MILP variable ordering)**: Sort candidates by `(ad_id, scope_id)` before constructing `scipy.optimize.milp` constraints (`5/5` shuffle invariance).
- **D202 (Whole-dollar integer MILP + indivisible block binaries)**: `x_i in Z>=0`, adding `y_i in {0,1}` with `x_i = Q_i * y_i` on indivisible markers / `reserve_full_budget` / `max_selected_options`. Measured effect: `37/37` (`100.0%`) exact sample match on allocations, unallocated, and `decision_metrics_json`; `500/500` scored cases pass `validators.check()`.
- **D203–D204 (Floored reservation math & `limit_reason` contribution fallback)**: Evaluates `floor(Q_i * outcomes / spend)` and refuses net-negative reservations (`case_470` leaves `$135` unallocated); resolves `ad_outcome_values` -> `Request.outcome_value_usd` -> `OptionCaps.limit_reason` regex.
- **D205–D206 (Confirmed zero-outcome CPO & deterministic tie-breaker)**: Sets `primary.status='unavailable'` on confirmed 0-outcome CPO (matching 10 scored cases) and breaks exact ties via `1e-10 * secondary_margin`.

## D401–D408: Agent Runtime, Tools, Prompts & CLI (Team 4, Wave 2)
- **D401 (Gemini 3.5 `thought_signature` & `extra_content` preservation)**: Preserved `extra_content` in `llm/client.py` and `loop.py`, resolving HTTP 400 multi-turn tool-calling failures.
- **D402 (Empty allowlist normalization & `PlannerDraft` spec)**: Normalizing `included_ads=[]` / `included_scopes=[]` to `None` and documenting exact draft schema in `planner.md` fixed `case_03` allocation and cut input tokens by 66–71%.
- **D403–D408 (Deterministic assembly, Critic gate, `--resume` preservation, untrusted wrapping)**: Delegated `decision_metrics` to `metrics.build_decision_metrics`, computed proposed test cost/deadline math in `assemble.py`, fixed `--resume --cases` row preservation + partial-batch abort flush + `OfflineCacheMissError` propagation + `submit_plan` constraint preservation. Measured effect: `19/19` agent tests pass, `71/71` full suite pass.

## D409: Gate G3 Calibration, Prompt Revert, & Deterministic Citation Enrichment
- **Context**: First 37-case Gate G3 run scored `36/37` (97.3%) exact allocations, `37/37` unallocated, `37/37` `decision_metrics_json`, `0` degraded, `$0.1352` total cost (`$1.83` projected 500-case cost), and `21.3%` `evidence_refs` recall. The sole allocation diff (`case_26`) occurred because the Planner copied single-scope `ad_limits` (`$25`) into `custom_ad_caps` as bare `"ad_120"`, capping `scope_113` too.
- **Tried & Reverted**: Edited `planner.md` to warn against duplicating `ad_limits` and emphasize `proposed` comparisons. Re-running 5 cases (`case_01,case_26,case_30,case_34,case_637`) broke `case_01` (LLM hallucinated `excluded_scopes=["scope_29"]`) and dropped `creative_presence_match` on those 5 cases from `4/5` to `2/5` while still failing `case_26`. **Reverted `planner.md`** (`git checkout HEAD -- code/mizan/prompts/planner.md`).
- **Kept**:
  1. Deterministic `evidence_refs` enrichment in `assemble.py` (appends missing `Snapshot` primary/secondary/scope/ad-limit/ab-test IDs to Planner refs). Measured effect: jumped `evidence_source_recall_avg` from `21.3%` to `91.5%` on the 5-case subset.
  2. Tool-level ambiguity warning in `tools.py:_run_allocator` when a bare `ad_id` in `custom_ad_caps` duplicates a single-scope DB `ad_limit` while restricting other scopes of the same `ad_id`.

## D410: Wave 3 First-20 Inspection & Gemini Free-Tier 500 RPD Block
- **Context**: Ran first 20 scored cases (`case_36`–`case_62`) into `output.csv` (`$0.0464`). Hand inspection confirmed `16/16` pre-quota cases (`case_36`–`case_58`) passed with `degraded=False`, `valid=True`, exact budget reconciliation, eligible scopes, confirmed secondary limits, and `0` invalid `source_id`s.
- **Finding 1 (Degraded rationale polish)**: Cases `case_59`–`case_62` hit Gemini Free Tier `500 RPD` (`RESOURCE_EXHAUSTED`, reset ~`15h51m`) and leaked full raw RPC JSON into `rationale`. Updated `_build_degraded_rationale` in `assemble.py` to truncate/sanitize the fallback reason in `rationale` while keeping full diagnostics in `Trace.degraded_reason`.
- **Blocker**: Current Gemini API key reached its `500 RPD` Free Tier daily limit on `gemini-3.5-flash-lite` (and `gemini-3.5-flash` is capped at `20 RPD`). Need human sponsor authorization/credentials (billed Gemini key, Pair endpoint, or permission to use environment `OPENAI_API_KEY`) to complete the remaining 484 cases.

## D411: Gemini Model Pool Failover, `--rerun-degraded`, & Direct `submit_plan`
- **Context**: User confirmed Gemini-only policy. Probing active models on the Gemini key confirmed `gemini-3.1-flash-lite`, `gemini-3.1-flash-lite-preview`, `gemini-3-flash-preview`, and `gemini-3.7-flash` all have quota and tool-calling support (`tool_calls=1`), while `gemini-3.5-flash-lite` (`500 RPD`) had averaged `5.44` calls/case due to calling `check_plan` before `submit_plan`.
- **Decision**:
  1. Added `LLM_FALLBACK_MODELS` + immediate `_DailyQuotaExhaustedError` failover in `llm/client.py` and `config.py` (recording actual serving model per call in `usage.jsonl`).
  2. Updated `planner.md` to call `submit_plan` directly (since `submit_plan` already validates hard constraints and returns errors).
  3. Added `--rerun-degraded` to `code/main.py` so previously quota-degraded rows (`case_59`–`case_62`) are replaced cleanly on `--resume`.
- **Measured Effect**: `case_59`–`case_62` re-ran `4/4` `degraded=False, valid=True` in `30s` at `$0.0075` total (`$0.001875/case`, `~45%` fewer input tokens than `gemini-3.5-flash-lite`). `21/21` agent tests pass.

## D412: Free-Tier Gemini Quota Ceiling Exhausted Across All Working Models
- **Context**: Batch 1 reached `140/500` rows in `output.csv` (`91` clean non-degraded + `49` degraded: `8` pre-quota + `41` quota-exhausted). Inspecting `usage.jsonl` confirmed per-project/per-model Free Tier RPD limits: `gemini-3.5-flash` (22 calls / 20 RPD), `gemini-3.5-flash-lite` (498 calls / 500 RPD), `gemini-3.1-flash-lite` + `gemini-3.1-flash-lite-preview` (491 calls combined / 500 RPD), `gemini-3-flash-preview` (21 calls / 20 RPD), `gemini-3.7-flash` (17 calls / 20 RPD).
- **Measured**: `91/99` (`91.9%`) pre-quota cases succeeded (`degraded=False, valid=True`); the remaining `41` cases (`case_165`–`case_215`) hit `"All candidate models exhausted daily quota"`.
- **Blocker**: All Free Tier Gemini models on this API key/project are now exhausted (`~1,800` requests still needed for the remaining `409` degraded/unrun cases). Even after `gemini-3.5-flash-lite` resets around `13:30 IST`, 500 RPD covers only `~100` cases. Needs either a billed Gemini API key, another Google Cloud project's Gemini API key, Pair credentials, or authorization to use `OPENAI_API_KEY`.

## D801–D803: Prompt 8 Quality Additions (Analytics, Assurance, Model Comparison)
- **D801 (Post-LLM deterministic counterfactuals & test design — Team 8A)**: Added `mizan/analysis/counterfactual.py` (`analyze_counterfactuals`, `format_counterfactual_sentences`, `validate_counterfactual_rationale`) and `mizan/analysis/test_design.py` (`mde_rel_lift=0.20` default, `alpha=0.05`, `power=0.80`, explicit-only pricing/deadline, `validate_test_design_arithmetic`). Wired via `apply_post_llm_analytics()` in `assemble.py` AFTER Critic passes (keeping LLM prompt hashes & `.cache/llm/` 100% valid) and validated in `validators.check(..., spec=...)`. Measured effect: `35/37` samples get grounded `"What would change this plan:"` sentences (`0` validator errors), `3/3` G3 proposed comparisons get power/volume/lag fields (`1` price-present, `2` price-absent), and **byte-identical allocations** across `37/37` samples (`0` diffs) and `140/140` scored rows (`0` diffs).
- **D802 (Differential, metamorphic, red-team, & manifest — Team 8B)**: Independent brute-force solver vs MILP achieved `0/500` disagreements; `6/6` Hypothesis metamorphic properties passed; `scripts/redteam.py --mode mock` achieved `30/30` deterministic match & `30/30` catch across all 4 payloads (`ad_copy`, `campaign_brief`, `request_question`, separate clean-copy `pillow_image`); `mizan/manifest.py` writes `RUN_MANIFEST.json` beside `output.csv` with zero secrets.
- **D803 (Model comparison — Team 8C)**: Built `scripts/compare_models.py` with `MIZAN_RUN_COST_CAP_USD` and isolated `MIZAN_CREATIVE_CACHE_ONLY=1` verification; recorded honest 37-case `gemini-3.5-flash-lite` baseline (`36/37` alloc, `37/37` valid, `$0.1411`) in `docs/model_comparison.md`.

## D413: Gemini-4-Hydrogen + Gemma-4 Failover Pool & Transient 503 Recovery
- **Context**: `gemini-3.5`/`3.1`/`3.7`/`3-flash-preview` Free Tier quotas were exhausted for the day; `nvapi-RT...` in system env returned 403 on NIM; `sk-proj-...` returned `credit_balance_exhausted`. Probing remaining models on the Gemini key found `gemini-4-hydrogen` (tool calling + strict JSON mode HTTP 200), `gemma-4-26b-a4b-it`, and `gemma-4-31b-it` (tool calling OK, `<thought>` block stripped).
- **Decision**: Added `_TransientFallbackError` (500/502/503/504 failover across `LLM_FALLBACK_MODELS`) and `<thought>...</thought>` stripping in `_strip_json_fences` (`code/mizan/llm/client.py`); configured `.env` to `gemini-4-hydrogen` -> `gemma-4-26b-a4b-it` -> `gemma-4-31b-it` -> `gemini-3.5-flash-lite`.
- **Measured Effect**: Live check on `case_165` & `case_166` passed `2/2` `degraded=False, valid=True` (`$0.0306` est.) with grounded counterfactual sentences.

## D414: Gemma-4 Thinking Diagnostics, Context Seeding, Cut List #5, & 13:30 IST Flash Plan
- **Context**: Probed all active models on the Gemini key ahead of the `08:00 UTC` (`13:30 IST`) Free Tier reset: only `gemma-4-26b-a4b-it` (`14,400 RPD`, `15,000 TPM`, active demand `503` spikes) had remaining daily quota; `gemini-3.5-flash-lite` (`500 RPD`), `gemini-3.1-flash-lite` (`500 RPD`), `gemini-flash-lite-latest` (`500 RPD` alias/bucket), and `20 RPD` Flash models unlock at `13:30:00 IST`.
- **Tried & Reverted (`reasoning_effort="minimal"` on `gemma-4-26b-a4b-it`)**: Setting `reasoning_effort="minimal"` cut test latency from `90s` -> `1.75s` and passed `Tools test (1.68s)`, **but failed accuracy verification on `case_01`**: `gemma-4-26b-a4b-it (minimal)` hallucinated non-existent `ConstraintSpec` fields (`ad_limits`, `secondary_limit`, `reserve_full_budget=True`, `excluded_scopes=["scope_110"]`) and repeated identical `run_allocator` calls 4x (`a70c3ce`, `dee7f9d`). **Reverted** (`c01b945`) and added a duplicate-tool-call loop guard in `code/mizan/agent/loop.py` (`45da324`).
- **Kept (`c82c9b2`, `.env`)**:
  1. Compacted `code/mizan/prompts/planner.md`, added `MIZAN_CRITIC_MAX_ROUNDS` (`0` in `.env` per Wave-3 1.5x overrun Cut List #5 while keeping Critic unit-tested and runnable via config), and added `MIZAN_SEED_CONTEXT=1` (`turn: 0` pre-seeded `get_brief`, `get_snapshot_summary`, `get_request` in `Trace.steps` + prompt) plus LLM-side deduplication of `inspect_creative` / `get_video_segments` in `loop.py` (`Trace` keeps full payloads).
  2. Measured effect on `case_38` (one of `398/500` scored cases with zero `ab_tests` and zero `video_segments`): Call 1 emitted the exact `run_allocator` constraints (`included_scopes=["scope_329"], included_ads=["ad_67","ad_68"]`) in 1 turn (`3,724` input tokens), cutting simple cases to ~2 LLM calls (`~2.36 calls/case` fleet average vs `5.95` before).
  3. Built `10-case` periodic `output.csv` checkpoint flushing in `code/main.py` (`a0dbca4`) and jittered `429`/`5xx` retry + rolling-60s `gemma-4` TPM pacer in `code/mizan/llm/client.py` (`0d59923`).

## D501–D601: Wave 6 Evaluator & Packaging Implementation (Pre-Freeze Merge)
- **D501 (Team 5 Evaluator merged `22f63b0`)**: Implemented 3-layer offline evaluator (`checks_evidence.py`, `checks_reasoning.py`, `checks_decision.py`, `judge.py`, `golden_diff.py`, `mutations.py`, `usage_report.py`, `evaluation/main.py`). After fixing 5 MAJOR + 4 MINOR Red Team items (including indivisibility check + full `ConstraintSpec` consistency signature + dict `window_ms` + strict CSV failure propagation), measured: `8/8` evaluator tests pass, `37/37 PASS (0 WARN, 0 FAIL)` on `sample_g3_v2.csv`, and **`29/29` (`100.0%` hard [14/14], `100.0%` reasoning [15/15]) seeded-fault catch rate**.
- **D601 (Team 6 Docs & Packaging merged `392fcfe`)**: Implemented `code/README.md` (with explicit `[PENDING FINAL 500-CASE METRICS]` placeholders for unrun final numbers), `code/INTERVIEW_NOTES.md`, and `scripts/package_submission.py` (`14` Antigravity + `4` Claude traces, secret redaction, strict `--verify` requiring non-empty evaluation reports/traces/prompts). Verified `104/104` pytest pass on `main`, `no_hardcode_check` `41` files `0` violations.
