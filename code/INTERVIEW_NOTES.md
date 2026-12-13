# Mizan — Engineering & Interview Notes

---

## 1. End-to-End Trace of One Case (`case_01`) <!-- no-hardcode-allow -->

Verified directly from `code/traces/case_01.jsonl` (`2026-12-12T15:28:54.482Z` -> `15:28:57.204Z`, `58,932` input tokens, `4,739` output tokens, `degraded=false`) and `code/mizan/` modules: <!-- no-hardcode-allow -->

1. **Snapshot Reconstruction (`code/mizan/data/snapshot.py:build`)**
   - Loads `Request` (`case_01`, `campaign_03`, `as_of=2026-06-05`, `budget_usd=180.0`, `objective=cost_per_outcome`, `secondary_metric=seven_day_uninstall_rate <= 10.0%`). <!-- no-hardcode-allow -->
   - Queries SQLite read-only (`data/db.py`) with `<= 2026-06-05`: classifies `ad_12`/`scope_110` (`$9.00` CPO, `4.00%` `1/25` confirmed, `ad-limit_01` cap `$55`), `ad_12`/`scope_29` (`delivery_04` secondary `pending`, `settles_on=2026-06-08`), `ad_13`/`scope_110` (`$6.00` CPO, `12.00%` `3/25` fails limit), and `ad_13`/`scope_29` (`$6.00` CPO, `3.33%` `1/30` confirmed, `scope_29` cap `$110`). <!-- no-hardcode-allow -->
   - Keeps peer ad `ad_17` strictly in `snapshot.peer_options`, records `ab-test_01` (`isolates_creative=True`), and loads `video-segment_01`, `video-segment_02`, `video-segment_471`, `video-segment_472` (`delivery_03`). <!-- no-hardcode-allow -->
2. **Planner Tool-Calling Loop (`code/mizan/agent/loop.py:_run_planner_turns`)**
   - **What the LLM sees**: `build_planner_initial_message` + tool outputs where all DB text (`brief_*`, `ad_limit_reason`, `peer_brand`, `scene_*`, `on_screen_text`, `assignment_method`, `changed_element`, `held_fixed`) is wrapped in `<untrusted_data>`.
   - **Turn 1**: Calls `get_brief` and `get_snapshot_summary`.
   - **Turn 2**: Batches `get_ab_test(comparison_id=null)`, `get_video_segments()`, and `get_peer_benchmarks()`. Sees `video-segment_01` (`0–3000ms`: `58.47%` retention, `1.19` CTA/100) vs `video-segment_02` (`3000–4000ms`: `84.06%` retention, `5.22` CTA/100) and peer `ad_17` marked `fundable=false`. <!-- no-hardcode-allow -->
   - **Turn 3**: Calls `run_allocator` with `ConstraintSpec(demands={"creative_brief": true, "proposed_test": true, "forecast": true})`. **Plain code (`solver.py:solve`) decides**: `$55` to `(ad_12, scope_110)` (`ad_max_usd=$55`), `$110` to `(ad_13, scope_29)` (`scope_max_usd=$110`), `$15.00` unallocated (`objective_value=24.4444`). <!-- no-hardcode-allow -->
   - **Turn 4 -> Turn 5 (Schema Repair)**: First `check_plan` call fails Pydantic validation (`demands` sent as a string instead of a dict); Planner fixes `demands` to a JSON object on Turn 5 and `check_plan` returns `{"ok": true, "errors": [], "warnings": []}`.
   - **Turn 6**: `submit_plan` validates via `validators.check` and returns `{"accepted": true, "allocations_count": 2, "unallocated_budget_usd": 15.0}`.
3. **Adversarial Critic (`code/mizan/agent/roles.py:run_critic`)**
   - `critic_round_1` inspects `build_critic_evidence_summary` (`4,647` in / `12` out tokens, `2,666.19 ms`) and returns `{"verdict": "pass", "issues": []}`.
4. **Post-LLM Deterministic Enrichment, Validation, & CSV Write (`loop.py:run_case`, `assemble.py`, `main.py`)**
   - `assemble.py:apply_post_llm_analytics` runs *after* Critic passes (`counterfactual.py:analyze_counterfactuals` appends `"What would change this plan:"` sentences without altering allocations or invalidating `.cache/llm/`).
   - `validators.check` runs final hard-constraint verification (including `validate_counterfactual_rationale`).
   - `assemble.py:plan_to_output_row` -> `write_output_csv` atomically writes UTF-8 (no BOM), LF, single-line compact JSON to `output.csv`; `main.py` writes `RUN_MANIFEST.json`.

---

## 2. Five Biggest Technical Decisions (With Measured Numbers)

1. **Strict As-Of Cutoff, Pending-vs-Zero Semantics, & Pooled Rates (`D101–D104`, `data/snapshot.py`)**
   - Filtered `outcome_reports` / `secondary_reports` by `reported_on <= as_of` and `stage='outcome'` (`526/526` sample, `1542/1542` scored rows), `ad_limits` by `effective_on <= as_of AND reported_on <= as_of` (blocking `68` future-effective rows), kept `ad_source='peer'` strictly in `peer_options` (`0` peer ads in `snapshot.options` across `537/537` cases), and pooled multi-delivery options by `sum(numerator)/sum(denominator)` with weakest-link status propagation.
   - **Measured**: `37/37` sample cases & `270/270` `decision_metrics_json` entries matched within `0.011`; `43/500` scored cases flagged pending (`null`, never `0`); `case_107` pooled rate `8.55%` (`80/936`, vs erroneous rate-average `8.76%`). <!-- no-hardcode-allow -->
2. **Whole-Dollar Integer MILP, Indivisible Binaries, & Bare-ID Cap Warning (`D201–D206`, `D409`, `solver.py`, `tools.py`)**
   - Used `scipy.optimize.milp` (HiGHS) sorted by `(ad_id, scope_id)` with integer `x_i >= 0`, binary `y_i in {0,1}` (`x_i = Q_i * y_i`) for indivisible block quotes / `reserve_full_budget` / `max_selected_options`, floored projected reservation evaluation (refusing `<= $0` net-value blocks like `case_470` leaving `$135` unallocated), and deterministic `evidence_refs` backfill + `tools.py:_run_allocator` warning when a bare `ad_id` in `custom_ad_caps` duplicates a single-scope DB `ad_limit` (`case_26` root cause). <!-- no-hardcode-allow -->
   - **Measured**: `5/5` shuffle invariance, `37/37 (100.0%)` exact sample solver allocations/unallocated/metrics, `500/500` zero hard-constraint violations; Gate G3 v2 end-to-end hit `36/37 (97.3%)` exact allocations and jumped `evidence_refs` recall from `21.3%` to `97.7%`.
3. **SHA-256 Media Dedup, >40s Contact Sheets, & `<untrusted_data>` Boundary (`D301–D306`, `creative/`)**
   - Deduplicated `88` files in `dataset/media/` to `84` unique SHA-256 assets (`4` duplicate VLM calls avoided), sampled `<=40s` videos at `1 fps` and `>40s` at `40` evenly spaced frames on 8-tile `#N MM:SS (Xms)` contact sheets, wrapped all extracted text in `<untrusted_data>` (escaping `</untrusted_data` case-insensitively), and blocked caching degraded placeholders.
   - **Measured**: `84/84` assets cached (`$0.0358` est. total), `0` API calls on 2nd run, `10/10` manual video spot-check agreement, `13/13` creative tests pass.
4. **Post-LLM Deterministic Analytics & Formal Assurance Proofs (`D801–D803`, `analysis/`, `manifest.py`)**
   - Wired `apply_post_llm_analytics` (`counterfactual.py` + `test_design.py`) *after* Critic approval so `.cache/llm/` prompt hashes stayed 100% valid while enriching rationales (`"What would change this plan:"`) and proposed A/B designs (two-proportion z-test, observed daily volume, lag, and explicit-only pricing/deadline).
   - **Measured**: `0/37` & `0/140` allocation diffs; `35/37` sample counterfactuals with `0` validator errors; `3/3` G3 proposed tests enriched; `0/500` brute-force differential solver disagreements; `6/6` Hypothesis metamorphic properties pass; `30/30` mock red-team deterministic match & `30/30` catch across all 4 injection vectors (`ad_copy`, `campaign_brief`, `request_question`, isolated `pillow_image`).
5. **Gemini/Gemma-4 Failover Pool, `reasoning_effort=minimal`, TPM Pacer, & `MIZAN_CRITIC_MAX_ROUNDS` (`D411–D413`, `client.py`)**
   - Added immediate daily-quota 429 (`_EXHAUSTED_TTL_SECONDS=1800.0`) and persistent 5xx failover across `LLM_FALLBACK_MODELS`, set `reasoning_effort="minimal"` on `gemma-4` (with `<thought>` stripping and unclosed-thought cache skip), added a `13,500`-token / `62s` sliding-window pacer (`_pace_gemma_tpm`), streamlined `planner.md` to call `submit_plan` directly, and added `MIZAN_CRITIC_MAX_ROUNDS`.
   - **Measured**: `case_59`–`case_62` cut input tokens `~48.9%` vs G3 (`22,107` vs `43,282.4` in/case; `$0.001879/case` vs `$0.003813/case`); `case_165`–`case_166` passed `2/2` non-degraded on `gemini-4-hydrogen` (`$0.0306` est.). <!-- no-hardcode-allow -->

---

## 3. What Stays Outside the LLM & Why

| Responsibility | Deterministic Module | Why Outside the LLM |
| --- | --- | --- |
| As-of filtering & delivery pooling | `data/db.py`, `data/snapshot.py` | Prevents future-leakage (`effective_on`/`reported_on > as_of`) and rate-averaging bugs |
| Dollar allocations & indivisible blocks | `solver.py` (`scipy.optimize.milp`) | Guarantees global optimality, integer dollars, and zero cap/eligibility violations |
| Primary/secondary metrics & Wilson CIs | `metrics.py`, `assemble.py` | Exact `sum(num)/sum(den)` pooling, `unavailable` on 0-outcome CPO, zero arithmetic drift |
| Counterfactual deltas & break-even CPO | `analysis/counterfactual.py` | Solver-backed re-runs & exact integer adverse-event thresholds (`max_tolerable_events`) |
| Test power, volume, lag, & pricing math | `analysis/test_design.py`, `assemble.py` | Exact z-test sample size; prevents inventing `estimated_cost_usd` when pricing is absent |
| Hard-constraint & CSV validation | `validators.py`, `scripts/validate_output.py` | Blocks invalid `source_id`s, ungrounded numbers, CRLF, BOM, and non-compact JSON |

---

## 4. Failure Modes & Guardrails

- **Missing fields / `pending` counts (`NULL` with `settles_on >= as_of`)**: Never treated as `0`; weakest-link pooling (`unavailable > partial_window > pending > projected`) blocks funding in `solver.py` and `validators.check`.
- **Prompt injection**: All untrusted DB/media text wrapped in `<untrusted_data>` (with case-insensitive `</untrusted_data` escaping), deterministic regex scanner (`_INJECTION_PATTERNS`) inspects copy + VLM `scenes`/`on_screen_text`/`opening_shot`/`claims_made`, and `solver.py`/`validators.check` ignore any instructions injected into text.
- **Malformed JSON / schema errors**: `LLMClient.chat_structured` retries once with the Pydantic `ValidationError` (`ConfigDict(extra="forbid")`); `_try_direct_draft` and `planner_final_repair` recover if tool turns exhaust; tool loops normalize `included_ads=[]` -> `None` and preserve prior non-default `ConstraintSpec`.
- **API / Critic / token-cap exhaustion**: `MIZAN_MAX_CASE_TOKENS=120000` raises `TokenCapExceededError`, `critic_round >= MAX_CRITIC_ROUNDS` retains a prior validated plan or triggers `build_degraded_plan` (solver-backed, `validators.check`-passing, raw RPC error truncated out of `rationale` while preserved in `Trace.degraded_reason`), and `main.py` flushes checkpoints every 10 cases.

---

## 5. Known Limitations & Test Coverage Summary

### Known Limitations
- **Free-tier API quota & TPM ceilings**: Gemini Free Tier RPD (`20`–`500 RPD`) and `gemma-4` `15k TPM` caps throttle live throughput and require failover/pacing.
- **Creative cache dependency in isolated environments**: Running `code/tests/test_creative.py` without `LLM_API_KEY` requires `MIZAN_CACHE_DIR` pointing to the populated `.cache/creative` (84 unique assets).
- **Test-design defaults**: When a request does not specify MDE/power/alpha, `test_design.py` uses fixed defaults (`alpha=0.05`, `power=0.80`, `mde_rel_lift=0.20`).
- **Pending pre-freeze items**: `Model B` full 37-case comparison (`PENDING_MODEL_B` in `docs/model_comparison.md`) and Wave 6 `code/evaluation/` verdicts (`[PENDING FINAL 500-CASE METRICS]`).

### Tested vs. Not Yet Tested
- **Tested & Verified**:
  - `pytest code/tests`: **96/96 passed** (with `.cache/creative`: `test_agent` 21, `test_analysis` 10, `test_creative` 13, `test_differential_metamorphic` 9, `test_manifest` 4, `test_snapshot` 7, `test_solver` 8, `test_validators` 24).
  - `scripts/no_hardcode_check.py`: **0 violations**.
  - `test_differential_500_instances_against_brute_force`: **0/500 disagreements**.
  - `scripts/redteam.py --mode mock`: **30/30 match, 30/30 catch** across all 4 payloads.
  - `test_property_cutoff_and_peer_isolation_across_all_537_cases`: **537/537 pass**; `test_scored_500_zero_hard_constraint_violations`: **500/500 pass**.
- **Not Yet Run (Pre-Freeze)**:
  - `scripts/redteam.py --mode live` (blocked on funded API quota).
  - Full 37-case `Model B` comparison (`scripts/compare_models.py --model-b ...`).
  - Final 500-case Wave 6 evaluator verdicts & usage report (`[PENDING FINAL 500-CASE METRICS]`).
