# Data Findings & Reverse-Engineering Rules Ledger (Team 1)

**Verified against:** all **37/37** sample cases (`270/270` `decision_metrics_json` entries, `37/37` `allocations_json` & `unallocated_budget_usd` exact matches) and all **500/500** scored cases in `dataset/marketing_requests.csv`.

---

## 1. Rules Ledger (Proven Against `dataset/sample_output.csv`)

### R1. As-Of Evidence Cutoff (`delivery_date`, `reported_on`, `effective_on`)
- **Rule:**
  - `delivery_report`: include only rows with `delivery_date <= request.as_of`.
  - `outcome_reports` and `secondary_reports`: include only rows with `reported_on <= request.as_of`. When multiple versions exist for the same `(delivery_id, event)` or `(delivery_id, metric)`, take the latest row by `(reported_on DESC, report_id DESC)`.
  - `ab_tests` and `video_segment_metrics`: include only rows with `reported_on <= request.as_of`.
  - `ad_limits`: include only rows with `effective_on <= request.as_of AND reported_on <= request.as_of`, taking the latest per `(ad_id, scope_id)` by `(effective_on DESC, reported_on DESC, limit_id DESC)`.
- **Proving Cases:**
  - Sample: `case_01` (`secondary-report_04` on `2026-06-05` is pending; `secondary-report_05` settles on `2026-06-08`; `ab-test_01` reported `2026-06-03`), `case_13` (`settles_on` on Jan 20 / Jan 23 after cutoff).
  - Scored 500: `case_161` (`delivery_649` has `outcome-report_1354` count=90 on `2026-09-14` vs `outcome-report_5217` count=83 on `2026-09-25`), `ad-limit_428`/`429`/`430` (`ad-limit_430` is reported `2026-12-17` for future `effective_on = 2026-12-21`).
- **Failures / Exceptions:** 0/37 sample, 0/500 scored. (Database `UNIQUE` constraints guarantee zero `reported_on` ties per `(delivery_id, event)` / `(delivery_id, metric)`, and 0 `effective_on` ties per `(scope_id, ad_id)`.)

### R2. `stage = 'funnel'` vs `stage = 'outcome'`
- **Rule:** `request.success_event` always matches rows with `stage = 'outcome'` (100% of matched campaign outcome rows: `526/526` in sample 37, `1542/1542` in scored 500). `stage = 'funnel'` holds intermediate metrics (`attributed_new_install`, `outbound_click`, `engaged_sessions`, etc.) and must NEVER be pooled into qualifying outcome counts.
- **Proving Cases:** `case_01` (`outcome-report_01` is `stage='funnel', attributed_new_install`, `outcome-report_02` is `stage='outcome', first_fulfilled_attributed_app_order`), `case_46`, `case_57` (ineligible scopes have only `stage='funnel'` `outbound_click`).
- **Failures / Exceptions:** 0/37 sample.

### R3. `settles_on == as_of` and Pending vs Confirmed vs Unavailable vs Partial Window
- **Rule:**
  - `confirmed`: latest `outcome_reports` row has `count IS NOT NULL` (and not marked partial in `measurement_definition`); latest `secondary_reports` row has `numerator IS NOT NULL AND denominator > 0`.
  - `pending`: `count IS NULL` (or `numerator IS NULL`) and `settles_on IS NOT NULL AND settles_on >= as_of`. Pending values are `None` (`null` in JSON) and `meets_limit` is `None`. Pending options are NEVER funded.
  - `unavailable`: missing report on or before `as_of`, `denominator == 0`, or `count IS NULL` with no future `settles_on >= as_of`. Note: for `cost_per_outcome`, a `confirmed` outcome count of `0` yields `OutcomeSummary(value=0, status="confirmed")`, while the derived ratio `spend / 0` is `unavailable` (`None`).
  - `partial_window`: `measurement_definition` explicitly flags `"partial export"` / `"partial window"` / `"partial day"` (seen only on `stage='funnel'` rows in this DB), or `secondary_reports.window_days` is shorter than an explicit day-count prefix in the metric name (e.g., `seven_day_*` with `window_days < 7`).
- **Proving Cases:**
  - `case_01` (`delivery_04`, `secondary-report_04` `numerator=None, settles_on='2026-06-08' > '2026-06-05'` -> `pending`, `meets_limit=None`), `case_13` (`unallocated=200` because pending options are not funded).
  - `case_35` (`dealer_no_show_rate` has `window_days=4`, marked `confirmed`), `case_636` & `case_637` (`workflow_verification_failure_rate` has `window_days=6`, marked `confirmed`), `case_27` (`coastal_collection_return_rate` has `window_days=3`, marked `confirmed`). These prove `window_days` is the case's review window, NOT a partial window, unless the metric name specifies a longer fixed window (`seven_day_*` is always `7`).
  - Scored 500: `case_55`, `case_109`, `case_119`, `case_124`, `case_168`, `case_172`, `case_281`, `case_482`, `case_571`, `case_578` (10 cases with confirmed `count = 0` on `cost_per_outcome`).
- **Empirical check on `settles_on == as_of`:** 0/37 sample cases and 0/500 scored cases have `count IS NULL` or `numerator IS NULL` with `settles_on == as_of` or `settles_on < as_of`; all 62 outcome NULLs and 77 secondary NULLs have `settles_on > as_of`. Treating `settles_on >= as_of` with NULL count as `pending` is conservative and consistent with the DB `CHECK (settles_on IS NULL OR (count IS NULL AND settles_on >= reported_on))`.
- **Failures / Exceptions:** 0/37 sample.

### R4. Delivery Pooling & Weakest-Status Propagation
- **Rule:** Group `delivery_report` rows by `(ad_id, scope_id)`.
  - Pool `spend_usd = sum(spend_usd)`, `impressions = sum(impressions)`, `clicks = sum(clicks)`, `outcomes = sum(count)`, `secondary_numerator = sum(numerator)`, `secondary_denominator = sum(denominator)`.
  - Secondary rate is ALWAYS pooled `round(100.0 * sum(numerator) / sum(denominator), 2)`, NEVER an average of per-delivery rates.
  - A pooled `(ad_id, scope_id)` option is `confirmed` ONLY if every contributing delivery is `confirmed`; otherwise it takes the weakest status (`unavailable` > `partial_window` > `pending` > `projected`), sets summary value to `None`, and records `pending_delivery_ids`.
- **Proving Cases:**
  - Sample: 0 multi-delivery `(ad_id, scope_id)` pairs in `sample_37`.
  - Scored 500: 10 cases have 2 deliveries per `(ad_id, scope_id)` (`case_58`, `case_107`, `case_161`, `case_355`, `case_412`, `case_449`, `case_457`, `case_565`, `case_638`, `case_639`). Specifically `case_107` (`ad_156, scope_160`): `80 / 936 = 8.55%` (vs average of `8.00%` and `9.52%` = `8.76%`), and `case_58` (`delivery_698` & `delivery_699` both pending outcomes).

### R5. Secondary Limit Scope (Per `(ad_id, scope_id)`, NOT Pooled Across Scopes)
- **Rule:** `secondary.meets_limit` is evaluated independently per `(ad_id, scope_id)` option against `request.secondary_operator` (`<=`, `<`, `>=`, `>`) and `request.secondary_limit_pct` using `value_pct = round(100.0 * num / den, 2)`. An ad that passes in one scope and fails in another scope (e.g., `ad_13` passes in `scope_29` at 3.33% and fails in `scope_110` at 12.0%) is eligible for funding in the passing scope only.
- **Proving Cases:** `case_01` (`ad_13` funded in `scope_29`, blocked in `scope_110`), `case_02` (`ad_05` funded in `scope_54` at 5.0%, blocked in `scope_40` at 20.0%), `case_17` (`ad_71` funded in `scope_63`, capped to $0 in `scope_114`).
- **Failures / Exceptions:** 0/37 sample.

### R6. Closed / Ineligible Scopes (`case_scopes.eligible`) & `max_spend_usd`
- **Rule:**
  - Scopes with `eligible == 0` cannot be funded (`0` allocation) and are OMITTED from `sample_output.csv`'s `decision_metrics_json` (`elig_pairs == dm_pairs` for `37/37` sample cases). In `Snapshot.options`, we include them with `eligible=False` so downstream planner/evaluator can inspect and explain why closed scopes received `$0`.
  - Scopes with `eligible == 1` and `max_spend_usd == 0.0` (e.g., `case_03` `scope_115` Twin Cities, `case_34` `scope_125`) appear in `decision_metrics_json` (`eligible=True`) but have `$0` available scope cap and receive `$0` allocation.
  - Scopes with `eligible == 1` and `max_spend_usd IS NULL` (`73` cases in scored 500, e.g., `case_38`, `case_60`, `case_63`) are uncapped at the scope level (bounded by `request.budget_usd` and any `ad_limits`).
- **Proving Cases:** `case_02..case_31` (`eligible == 0` omitted from `dm`), `case_03` (`scope_115` has `eligible=1, max_spend_usd=0.0`, appears in `dm`, gets `$0`), `case_34` (`budget=0, max_spend_usd=0.0`).
- **Failures / Exceptions:** 0/37 sample.

### R7. Objectives: `cost_per_outcome`, `max_confirmed_outcomes`, `net_value`
- **Rule:**
  - `cost_per_outcome`: `primary.name = "cost_per_outcome"`, `unit = "USD"`, `value = round(spend_usd / outcome_count, 2)` (unavailable if `outcome_count == 0`). Ranking efficiency: `outcome_count / spend_usd` (equivalently lowest cost per outcome).
  - `max_confirmed_outcomes`: `primary.name = "max_confirmed_outcomes"`, `unit = "count"`, `value = outcome_count`. Under budget & scope caps, maximizing total expected outcomes per dollar ranks by `outcome_count / spend_usd` (confirmed in `case_03`).
  - `net_value`: `primary.name = "net_value"`, `unit = "USD"`, `value = round(outcome_count * (outcome_value_usd - incentive_cost_usd) - spend_usd, 2)`. Under budget & scope caps, ranking is by **net value per dollar of spend** (`net_value / spend_usd`), NOT raw total historical `net_value`!
- **Proving Cases:** `case_03` (`max_confirmed_outcomes`), `case_12` (`net_value`: Midwest `scope_101` $5.39/$ ranked ahead of Northeast `scope_46` $4.70/$ despite lower raw net value $329 < $343), `case_27` (`net_value` with `outcome_value_usd=42.0`: `19 * 42 - 71 = 727.0`).
- **Scored 500 Flag (IMPORTANT FOR TEAM 2):** In `marketing_requests.csv`, 16 of 52 `net_value` cases have `outcome_value_usd == None` (empty CSV cell) and specify per-ad signed contribution terms inside `request.question` (e.g., `case_36`, `case_44`, `case_59`, `case_145`, `case_158`, `case_245`). Also 10 `net_value` cases have non-null `incentive_cost_usd` (`0.55` to `2.00`) and full-budget indivisible reservation rules in `question`.

### R8. `unallocated_budget_usd`, Caps, & Whole-Dollar Rounding
- **Rule:**
  - `unallocated_budget_usd = request.budget_usd - sum(allocations.allocation_usd)`.
  - Proposed test costs NEVER reduce `allocations` or `unallocated_budget_usd` (`unallocated_budget_usd` is purely rollout remainder; confirmed in `case_636`, `case_637`).
  - `scope.max_spend_usd` is a **shared cap** across all ads funded in that scope; `ad_limits.max_spend_usd` is a **per-(ad_id, scope_id) cap**. When the top ad hits its `ad_limit` before exhausting `scope.max_spend_usd`, the next-best passing ad in the same scope fills the remaining scope capacity.
  - All `request.budget_usd` (`537/537`), `case_scopes.max_spend_usd`, `ad_limits.max_spend_usd`, and `sample_output.csv` allocations (`37/37`) are whole USD integers (no fractional-dollar rounding discrepancies observed in `sample_37`; greedy/LP on integer budgets & integer caps produces integer allocations).
- **Proving Cases:** `case_01` (`ad_limit=55` + `scope_29=110`, `unalloc=15`), `case_16` (`ad_69` takes $30 in `scope_93`, `ad_70` takes remaining $45 of $75 scope cap), `case_26` (`ad_120` hits $25 ad cap in `scope_70`, `ad_117` takes $50 under same $105 scope cap), `case_35` (`ad_75` capped at $0, `ad_76` capped at $50, `unalloc=20`), `case_636`, `case_637`.
- **Scored 500 Flag (IMPORTANT FOR TEAM 2):** `case_63` (and similar block-quote cases) have `"indivisible"` / `"No partial placement"` in `ad_limits.reason` and `request.question`.
- **Failures / Exceptions:** 0/37 sample (`37/37` exact allocation & unallocated match).

### R9. Peer Ads (`ad_source = 'peer'`)
- **Rule:** Peer ads (`ads.ad_source == 'peer'`) run in `case_scopes` with `case_id IS NULL, eligible IS NULL, max_spend_usd IS NULL`. They are NEVER placed in `snapshot.options` and NEVER funded. They are stored in `snapshot.peer_options` (matched by `ads.campaign_id == request.campaign_id` with `delivery_date <= as_of`). Note that peer deliveries often record their own `stage='outcome'` event and `secondary_reports.metric` (different from `request.success_event` / `request.secondary_metric`), so `snapshot.peer_options` falls back to the peer's own `stage='outcome'` and available secondary metric when an exact match is absent.
- **Proving Cases:** `case_33` (`ad_91` Meesho, `delivery_736` cited as non-comparable peer benchmark; `snapshot.peer_options` contains `ad_91` and `ad_88`).
- **Scored 500:** 168 cases have `peer_options`.

### R10. Cited `evidence_refs_json` Source IDs
- **Rule:** Across the 37 sample outputs (`752` total refs), cited `source_id`s cover all 9 entity prefixes: `case_*` (37), `scope_*` (67), `ad_*` (15), `ad-limit_*` (10), `delivery_*` (78), `outcome-report_*` (269), `secondary-report_*` (270), `ab-test_*` (2), `video-segment_*` (4). `Snapshot.all_source_ids` exposes every valid primary key visible at `as_of`.

---

## 2. Scored 500 Dataset Summary Statistics

| Property | Count (out of 500) |
| --- | --- |
| Cases with >=1 pending outcome/secondary option | 43 |
| `cost_per_outcome` cases with confirmed `count = 0` | 10 |
| Cases with active `ad_limits` (`effective_on <= as_of` & `reported_on <= as_of`) | 248 |
| Cases with completed `ab_tests` (`reported_on <= as_of`) | 96 |
| Cases with `video_segment_metrics` (`reported_on <= as_of`) | 26 |
| Cases with `peer_options` (same `campaign_id`) | 168 |
| Cases with multi-delivery `(ad_id, scope_id)` options | 10 |
| Cases with `eligible=1` & `max_spend_usd IS NULL` scope | 73 |
| `net_value` cases missing `outcome_value_usd` in CSV (in `question`) | 16 |
| `net_value` cases with `incentive_cost_usd` | 10 |

---

## 3. Acceptance Test Results (Worktree `C:\projects\mizan-wt-t1`)

Ran `python -m pytest tests/test_snapshot.py -v` -> **6/6 passed in 6.91s**:
- `test_all_30_briefs_parse`: **30/30** briefs parsed.
- `test_sample_37_reproduces_decision_metrics_exactly`: **37/37** sample cases, **270/270** `decision_metrics_json` entries matched within `0.011` (`primary.value`, `primary.status`, `secondary.value`, `secondary.status`, `meets_limit`, exact eligible `(ad_id, scope_id)` set equality).
- `test_cutoff_moves_settled_to_pending_and_reverts_revisions`: Verified `case_01` (`2026-06-08` -> `2026-06-05` flips `secondary-report_05` to pending `secondary-report_04`, `2026-06-02` drops `ab-test_01`) and `case_161` (`2026-09-25` -> `2026-09-18` reverts `outcome-report_5217` to `outcome-report_1354`).
- `test_ad_limits_respect_effective_on_and_reported_on`: Verified `scope_1017 / ad_50` on `2026-12-18` selects `ad-limit_429` ($0), ignoring `ad-limit_430` (`reported_on='2026-12-17'`, `effective_on='2026-12-21'`).
- `test_pooled_multi_delivery_and_zero_outcomes`: Verified `case_107` pooling (`80/936 = 8.55%`) and `case_55` confirmed `0` outcome (`unavailable (0 outcomes)`).
- `test_property_cutoff_and_peer_isolation_across_all_537_cases`: **537/537** cases (37 sample + 500 scored) verified with 0 `delivery_date > as_of`, 0 `reported_on > as_of`, 0 `effective_on > as_of`, and 0 peer ads in `snapshot.options`.
