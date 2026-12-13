# Mizan — Campaign Budget & Creative Allocation Agent

Mizan is a hybrid tool-calling agent and deterministic optimization pipeline for **Are the Campaigns Working?**. It recommends how to split each client's remaining ad budget across eligible `(ad_id, scope_id)` placements, cites as-of historical evidence, analyzes or designs A/B comparisons, and produces grounded creative recommendations—while enforcing every hard constraint, calculation, and cutoff rule in plain Python code.

---

## 1. Design Principle: Model Describes, Plain Code Decides

1. **Plain code owns every number and constraint.** The LLM never computes dollars, metrics, rates, sample sizes, or counterfactual deltas. All allocations come from the integer/binary MILP solver in `code/mizan/solver.py:solve`, all metrics from `code/mizan/metrics.py`, all test-design math from `code/mizan/analysis/test_design.py`, all counterfactuals from `code/mizan/analysis/counterfactual.py`, and all validation from `code/mizan/validators.py:check`.
2. **Strict `as_of` cutoff.** Every SQLite query in `code/mizan/data/db.py` filters `delivery_date <= as_of`, `reported_on <= as_of`, and `effective_on <= as_of AND reported_on <= as_of` (for `ad_limits`). Pending counts (`NULL` with `settles_on >= as_of`) are never coerced to `0` and never funded.
3. **Untrusted data boundary.** Request questions, campaign briefs, ad copy, CTAs, limit reasons, and VLM creative observations are wrapped in `<untrusted_data label="...">...</untrusted_data>` tags (`code/mizan/creative/describe.py:wrap_untrusted_text`, `code/mizan/agent/assemble.py:wrap_snapshot_summary_untrusted`).
4. **Single LLM gateway.** Every model call routes through `code/mizan/llm/client.py:LLMClient` for retry, daily-quota/5xx failover, `gemma-4` TPM pacing, SHA-256 disk caching, token caps, and `usage.jsonl` logging.

---

## 2. Setup & Environment Variables

### Installation
Tested on Python 3.14.2 (requires Python 3.11+). From the repository root (or extracted `code.zip` root):

```bash
pip install -r code/requirements.txt
# (Or inside an extracted code.zip directory:)
pip install -r requirements.txt
```

Dependencies declared in `code/requirements.txt`: `pydantic>=2.0`, `scipy>=1.11`, `openai>=1.30`, `httpx>=0.27`, `python-dotenv>=1.0`, `pillow>=10.0`, `opencv-python>=4.9`, `pytest>=8.0`, `hypothesis>=6.0`.

### Environment Configuration
Copy `.env.example` to `.env` (never commit `.env`) and set your API key:

```bash
cp code/.env.example .env
```

All configuration is resolved in `code/mizan/config.py:get_settings` and `resolve_dataset_dir`:

| Variable | Default / Example | Purpose |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` | OpenAI-compatible or Anthropic base URL |
| `LLM_API_KEY` | *(required for live calls; fallback: `GEMINI_API_KEY`)* | API key read only by `mizan/config.py` & `mizan/llm/client.py` |
| `LLM_PROVIDER` | `openai_compat` | `openai_compat` or `anthropic` |
| `MODEL_PLANNER` | `gemini-3.5-flash-lite` (`.env.example`: `gemini-3.1-flash-lite`) | Tool-calling Planner model |
| `MODEL_VISION` | `gemini-3.5-flash-lite` | Multimodal VLM for `creative/describe.py` |
| `MODEL_CRITIC` | `gemini-3.5-flash-lite` (`.env.example`: `gemini-3.1-flash-lite-preview`) | Adversarial Critic model |
| `MODEL_JUDGE` | `gemini-3.5-flash-lite` (`.env.example`: `gemini-3.7-flash`) | Evaluator LLM judge model |
| `LLM_FALLBACK_MODELS` | `""` (comma-separated failover pool) | Ordered failover models on daily-quota 429 or persistent 5xx |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature (included in cache key) |
| `LLM_MAX_TOKENS` | `4096` | Max output tokens per call |
| `MIZAN_MAX_CASE_TOKENS` | `120000` | Hard per-case token cap (`TokenCapExceededError`) |
| `MIZAN_COST_CAP_USD` | `22.0` | Projected 500-case cost abort cap (checked after 37+ cases) |
| `MIZAN_RUN_COST_CAP_USD` | *(unset)* | Optional raw spend cap for an individual batch run |
| `MIZAN_CRITIC_MAX_ROUNDS` | `2` | Max Critic adversarial review rounds per case (`0` skips Critic) |
| `DATASET_DIR` | `./dataset` (fallback `MIZAN_DATASET_DIR`) | Path to kickoff SQLite/CSV/briefs/media directory |
| `MIZAN_CACHE_DIR` | `<repo>/.cache` | Disk cache root (`llm/`, `creative/`, `frames/`) |
| `MIZAN_TRACES_DIR` | `code/traces` | Directory for per-case JSONL `Trace` files |
| `MIZAN_USAGE_LEDGER` | `<repo>/usage.jsonl` | Append-only per-call token/latency/cache ledger |
| `MIZAN_OFFLINE` | `0` | Set `1` (or pass `--offline`) to replay strictly from disk cache |
| `MIZAN_CREATIVE_CACHE_ONLY` | `0` | Set `1` to forbid uncached VLM creative calls while allowing Planner calls |

---

## 3. Exact Commands to Reproduce, Replay, Evaluate, & Test

### Reproduce `output.csv` (from repository root)
```bash
python code/main.py --workers 8 --resume
```
Useful flags implemented in `code/main.py:build_parser`:
- `--limit N` / `--cases id1,id2`: run a subset of requests (preserving existing valid rows under `--resume`).
- `--rerun-degraded`: re-run rows flagged `degraded=true` in traces or rationale while preserving clean rows.
- `--input PATH` / `--output PATH`: override input requests CSV or output CSV path.
- Running from an extracted `code.zip` directory (with `./dataset` or `DATASET_DIR` set):
  ```bash
  python main.py --workers 8 --resume --output output.csv
  ```

### Offline Cache Replay (Zero API Calls)
```bash
python code/main.py --offline --output .cache/offline_replay.csv
```
Raises `OfflineCacheMissError` (`code/mizan/llm/client.py:LLMClient.chat`) if any required prompt/response is missing from `.cache/llm/`.

### Evaluator & Output Validation
- **Deterministic CSV & contract validator**:
  ```bash
  python scripts/validate_output.py --csv output.csv --requests dataset/marketing_requests.csv
  ```
- **Full-agent evaluator (Wave 6)**:
  ```bash
  python code/evaluation/main.py --csv output.csv --requests dataset/marketing_requests.csv --out code/evaluation/evaluation.md --usage-out code/evaluation/usage_report.md
  ```
  > Note: Wave 6 evaluator modules (`code/evaluation/main.py`, `common.py`, `checks_evidence.py`, `checks_reasoning.py`, `checks_decision.py`, `judge.py`, `golden_diff.py`, `mutations.py`, `usage_report.py`) are `[PENDING FINAL 500-CASE METRICS]` until Wave 6 integration and Gate G5 complete.

### Automated Test & Anti-Hardcode Suite
```bash
# Point MIZAN_CACHE_DIR to the precomputed .cache/creative directory if running from a linked worktree
MIZAN_CACHE_DIR=/path/to/Mizan/.cache python -m pytest code/tests -q
python scripts/no_hardcode_check.py
```

---

## 4. Architecture & Dataflow

```text
dataset/ (8 SQLite DBs + 30 campaign_briefs/*.md + media/ + marketing_requests.csv)
   │
   ▼
[1] Data & Cutoff Layer (mizan/data/db.py, briefs.py, snapshot.py:build)
   │  • Enforces delivery_date <= as_of, reported_on <= as_of, effective_on <= as_of
   │  • Pools multi-delivery options (sum(num)/sum(den), weakest-link status)
   │  • Isolates ad_source='peer' into snapshot.peer_options (never funded)
   │  • Classifies stage='outcome' vs 'funnel'; marks NULL + settles_on>=as_of as pending
   ▼
[2] Creative Intelligence (mizan/creative/frames.py & describe.py)
   │  • SHA-256 media dedup (88 files -> 84 unique assets); carousel split on '\n'
   │  • Videos <=40s at 1fps; >40s at 40 evenly spaced frames on 8-tile contact sheets
   │  • Timestamped #N MM:SS (Xms) banners; windowed re-query via window_frames()
   │  • <untrusted_data> boundary + deterministic detect_prompt_injection()
   ▼
[3] Planner <-> ToolRuntime Loop (mizan/agent/loop.py, roles.py, tools.py, llm/client.py)
   │  • 12 OpenAI-format tools (snapshot, pooled performance, A/B, video segments,
   │    creative inspection, language check, peer benchmarks, run_allocator, check/submit)
   │  • Preserves extra_content/thought_signature; 1 JSON schema repair via chat_structured()
   │  • Planner extracts ConstraintSpec -> calls run_allocator() -> MILP solver decides $
   ▼
[4] Deterministic Solver & Metrics (mizan/solver.py:solve, mizan/metrics.py)
   │  • scipy.optimize.milp (HiGHS) over whole-dollar x_i in Z>=0 + indivisible y_i in {0,1}
   │  • Enforces eligibility, confirmed outcome/secondary, secondary limit, scope/ad/capacity caps
   │  • Post-solve _verify_solution() & compute_sensitivity() (Wilson CI, 1-event flip)
   ▼
[5] Adversarial Critic Gate (mizan/agent/roles.py:run_critic, loop.py)
   │  • Up to MIZAN_CRITIC_MAX_ROUNDS (max 2) auditing claims, A/B credit, citations, test math
   │  • Retains prior validated plan on revision exhaustion or builds deterministic fallback
   ▼
[6] Post-LLM Deterministic Analytics & Assembly (mizan/agent/assemble.py, analysis/)
   │  • apply_post_llm_analytics() runs AFTER Critic passes (preserves LLM cache hashes):
   │    - counterfactual.py:analyze_counterfactuals() -> "What would change this plan:" (<=2 sents)
   │    - test_design.py:enrich_comparison_with_design() -> 2-proportion power, volume, lag, cost
   │  • Deterministic decision_metrics (metrics.build_decision_metrics) + evidence_refs backfill
   ▼
[7] Hard Validation, CSV Export, & Run Manifest (validators.py, main.py, manifest.py)
      • validators.check() verifies budget reconciliation, caps, statuses, metrics, comparisons,
        evidence_refs, rationale consistency, and counterfactual numeric grounding
      • write_output_csv() writes atomic UTF-8 (no BOM), LF, single-line compact JSON -> output.csv
      • write_run_manifest() writes secret-free RUN_MANIFEST.json beside output.csv
```

---

## 5. Technical Mechanics (Verified Against Code)

### A/B Comparisons & Proposed Test Design
- **Completed comparisons (`ab_tests`)**: `code/mizan/data/snapshot.py:_infer_isolates_creative` and `code/mizan/creative/describe.py:inspect_ab_test_isolation` check both DB metadata (`held_fixed` covering audience/placement/offer, `changed_element` free of multi-change clauses) and actual creative diffs (`ad_copy_differs`, `cta_differs`, `media_differs`, `scope_held_fixed`). Only when `isolates_creative=True` (`credit_rule="single_element"`) may a single creative element be credited; otherwise `credit_rule="full_ad_only"`.
- **Proposed tests**:
  - `code/mizan/agent/assemble.py:compute_proposed_test_feasibility` computes `estimated_cost_usd = num_arms * arm_cost_usd + one_time_fees_usd` and `fits_budget` against `unallocated_budget_usd` (rollout allocations are never reduced for proposed test budgets), plus `fits_deadline` using `(as_of + delivery_days + reporting_days) <= test_deadline`.
  - `code/mizan/analysis/test_design.py:design_proposed_test` computes a two-sided two-proportion z-test (`compute_two_proportion_sample_size`, defaults `alpha=0.05`, `power=0.80`, `mde_rel_lift=0.20`), picks the aligned funnel denominator over confirmed-outcome options (`_choose_funnel_denominator`), derives observed daily volume from `delivery_date <= as_of`, computes observed reporting lag (`_compute_observed_reporting_lag` from `settles_on - reported_on`, falling back to `secondary.window_days`), and enforces `estimated_cost_usd=None` whenever `spec.test_pricing.arm_cost_usd` is absent (`validate_test_design_arithmetic`).

### Counterfactual Sensitivity (`What would change this plan:`)
Implemented in `code/mizan/analysis/counterfactual.py`:
- `analyze_counterfactuals` enumerates all eligible options under `ConstraintSpec` and computes:
  1. `pending_secondary` / `unknown_secondary`: deep-copies `Snapshot`, flips the option to `secondary.status="confirmed", meets_limit=True`, and re-runs `solver.solve` to measure exact `allocation_delta_usd`, `outcomes_delta`, `blended_cpo_delta_usd`, and `net_value_delta_usd`.
  2. `pending_primary`: computes `break_even_cpo_usd` and `break_even_outcomes` (`_compute_pending_primary_breakeven`), respecting scope/ad/capacity caps, remaining scope headroom, indivisible block quotes, and `enters_via_unallocated`.
  3. `borderline_secondary`: for funded options whose 95% Wilson CI (`metrics.wilson_interval`) crosses `limit_pct` or where 1 additional adverse event flips compliance, computes `max_tolerable_events`, `min_failing_events`, and the exact counterfactual allocation shift if breached.
- `format_counterfactual_sentences` emits up to 2 prioritized sentences prefixed by `"What would change this plan:"`, and `validate_counterfactual_rationale` (invoked by `validators.check`) rejects any ungrounded numbers, sign inversions, or cross-option number mismatches.

### Validation & 3-Layer Checks
`code/mizan/validators.py:check` enforces:
1. Budget reconciliation (`abs((sum(allocations) + unallocated) - budget_usd) <= 0.01`), non-negative integer/finite allocations, and no duplicate `(ad_id, scope_id)` pairs.
2. Campaign ownership (`ad_source == "campaign"`), option & scope eligibility, confirmed outcomes (blocking `outcome == 0` under `cost_per_outcome`), confirmed secondary limit compliance, and `ad_max_usd`, `scope_max_usd`, and `capacity_units` caps.
3. Exact `decision_metrics` cross-check against `Snapshot` (`_check_decision_metrics`, `METRIC_TOLERANCE = 0.05`), `comparisons` ID and arithmetic validation (`_check_comparisons`), non-empty `evidence_refs` whose `source_id`s exist in `Snapshot.all_source_ids`, rationale numeric consistency (`_check_rationale`), and counterfactual numeric grounding (`validate_counterfactual_rationale`).
4. Output CSV integrity (`validate_output_csv` & `scripts/validate_output.py`): UTF-8 without BOM, strict LF line endings, RFC-4180 `csv.reader(io.StringIO(...))` parsing, compact single-line JSON arrays, and 100% `case_id` coverage.

### Nondeterminism & Cost Controls
- **Content-hash disk cache (`code/mizan/llm/client.py:_canonical_hash`)**: Hashes `(provider, base_url, model, messages, tools, tool_choice, response_format, temperature, max_tokens[, reasoning_effort])` via SHA-256 into `.cache/llm/<sha>.json`. Under `LLM_TEMPERATURE=0.0`, cached `--offline` replays are byte-identical (`0` API calls).
- **Truncated-thought & malformed-JSON protection**: `client.py:LLMClient.chat` skips caching incomplete `<thought>` outputs without `</thought>`, `_strip_json_fences` strips `<thought>...</thought>` blocks and code fences, and `chat_structured` retries malformed structured outputs once with the Pydantic `ValidationError` message.
- **Deterministic solver ordering**: `solver.py:_build_candidates` sorts options by `(ad_id, scope_id)` and uses a deterministic tie-breaker (`1e-10 * sec_tiebreak + 1e-12 * (m - i)`).
- **Rate, quota, & cost guards**: `client.py:_pace_gemma_tpm` enforces a `13,500`-token / `62s` sliding window for `gemma-4` models (`reasoning_effort="minimal"`); daily-quota 429s mark the model exhausted for `_EXHAUSTED_TTL_SECONDS = 1800.0` and fail over across `LLM_FALLBACK_MODELS`; `main.py:check_cost_guard` aborts if `MIZAN_RUN_COST_CAP_USD` is exceeded or projected 500-case cost after 37+ cases exceeds `MIZAN_COST_CAP_USD` (`$22.0`).

---

## 6. Measured Results & Pre-Freeze Benchmarks

All figures below were measured directly in the repository (`DECISIONS.md`, `docs/STATUS.md`, `docs/model_comparison.md`):

- **Unit, differential, metamorphic, & red-team suites**:
  - `pytest code/tests`: **96/96 passed** (with `.cache/creative` precomputed cache; covers Snapshot, Creative, Validators, Solver, Agent, Analysis, Manifest, and Differential/Metamorphic tests).
  - `scripts/no_hardcode_check.py`: **0 violations** across all scanned non-test files under `code/`.
  - Differential brute-force check (`test_differential_500_instances_against_brute_force`): **0/500 disagreements** across all 3 objectives.
  - Metamorphic Hypothesis suite (`test_differential_metamorphic.py`): **6/6 properties passed**.
  - Dynamic injection red-team (`scripts/redteam.py --mode mock`): **30/30 deterministic match**, **30/30 validator pass**, **30/30 tamper reject**, **30/30 catch** across all 4 payloads (`ad_copy`, `campaign_brief`, `request_question`, separate clean-copy `pillow_image`).
- **Precompute & Gate G3 (37-case sample benchmark, `gemini-3.5-flash-lite`)**:
  - Media precompute: **84/84 unique assets** cached (`$0.0358` est., `0` API calls on 2nd run, `10/10` video spot-check agreement).
  - Gate G3 v2 37-case sample run: **37/37 valid** (`0` degraded), **36/37 (97.3%)** exact allocations, **37/37 (100.0%)** unallocated & `decision_metrics_json`, **97.7%** `evidence_refs` recall, `$0.1411` total (`$0.003813/case`).
  - Post-LLM Prompt 8 integration check: **0/37** sample allocation diffs and **0/140** partial-scored allocation diffs; **35/37** sample cases received grounded counterfactual sentences (`0` validator errors).

### Post-Freeze 500-Case Run & Wave 6 Evaluation
- **Final 500-case CSV coverage & validator status**: `[PENDING FINAL 500-CASE METRICS]`
- **Wave 6 Evaluator (`evaluation/evaluation.md`) verdicts**: `[PENDING FINAL 500-CASE METRICS]`
- **Final Token & Cost Totals (`evaluation/usage_report.md`)**: `[PENDING FINAL 500-CASE METRICS]`
- **`RUN_MANIFEST.json` commit / hash summary**: `[PENDING FINAL 500-CASE METRICS]`
