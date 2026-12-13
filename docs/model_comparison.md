# Mizan Model Comparison (`docs/model_comparison.md`)

## 1. Comparison Protocol & Rules

- **Benchmark**: 37 sample requests (`dataset/sample_marketing_requests.csv`) scored against `dataset/sample_output.csv` via `scripts/scoreboard.py` and `mizan/validators.py`.
- **Fixed Creative Cache**: `--creative-offline` keeps `C:\projects\Mizan\.cache\creative` (`84` unique precomputed VLM asset descriptions) fixed across runs so model comparisons isolate Planner/Critic performance without re-running VLM extraction.
- **Comparison Budget Cap**: `$3.00` (`--budget-cap 3.0`), enforced before launching each model run (via `main.py` pricing rates) and mid-run via both `MIZAN_RUN_COST_CAP_USD` (raw per-run spend abort) and `MIZAN_COST_CAP_USD`.
- **Switching Rule**: Switch from Model A (`gemini-3.5-flash-lite`) to Model B only if Model B achieves:
  1. `>= 3.0` percentage points gain on the 37-case sample score with no validator regression, **OR**
  2. `>= 30%` lower estimated cost at equal or higher sample score and validator pass rate.
- **Current Decision**: **`PENDING_MODEL_B`** — A full 37-case sample run for Model B has **not** been executed yet due to API quota exhaustion (see Section 4). No 37-case metrics for Model B are extrapolated or fabricated.

---

## 2. Measured 37-Case Baseline — Model A (`gemini-3.5-flash-lite`)

Measured directly by running:

```powershell
python scripts/compare_models.py --baseline-a C:\projects\Mizan\.cache\sample_g3_v2.csv --model-a gemini-3.5-flash-lite
```

| Metric | `gemini-3.5-flash-lite` (Gate G3 v2) |
| --- | --- |
| Source CSV | `C:\projects\Mizan\.cache\sample_g3_v2.csv` |
| Matched Sample Cases | `37/37` |
| Exact Allocation Match | `36/37 (97.3%)` (sole diff: `case_26`) |
| Unallocated Budget Match | `37/37 (100.0%)` |
| Decision Metrics Exact | `37/37 (100.0%)` |
| Creative Presence Match | `36/37 (97.3%)` |
| Comparisons Status Match | `33/37 (89.2%)` |
| Evidence Source Recall Avg | `97.7%` |
| Composite Score (6-col avg) | `96.92%` |
| Validator Pass Rate | `37/37 (100.0%)` (`validate_output_csv`: PASS, `0` errors) |
| Degraded Cases | `0/37` |
| Critic Revision Rate | `0/37 (0.0%)` (`0` revise steps across `37` critic reviews) |
| Avg Tokens / Case (`in / out`) | `43,282.4 / 1,890.9` (`1,601,447` in / `69,963` out total across `220` calls) |
| Avg Latency / Case (`usage.jsonl`) | `37,488.1 ms` (`37.49 s/case` across latest full uncached session, `37` cases; `4,633.5 ms` in the G3 v2 rerun where planner turns hit cache) |
| Estimated Cost / Case (`main.py` rates) | `$0.003813` (`$0.075/1M` in, `$0.30/1M` out) |
| Estimated Total 37-Case Cost | `$0.1411` |

---

## 3. Measured Partial-Run Data from `usage.jsonl` & `code/traces/` (Non-Sample Scored Cases)

While a full 37-case sample comparison for Model B is blocked on API quota, Wave 3 scored-case runs in `C:\projects\Mizan\code\traces\` and `C:\projects\Mizan\usage.jsonl` provide real per-case token, latency, critic, and cost measurements (note differing sample sizes and the D411 direct-`submit_plan` prompt change enabled prior to `case_59`):

| Model (Primary Planner) | Cohort & Sample Size | Clean / Total | Avg Tokens / Case (`in / out`) | Critic Revision Rate | Avg Uncached Latency / Case | Est. Cost / Case |
| --- | --- | --- | --- | --- | --- | --- |
| `gemini-3.5-flash-lite` | Sample Gate G3 v2 (`n = 37`, `.cache/sample_g3_v2.csv`) | `37 / 37` | `43,282.4 / 1,890.9` | `0/37 (0.0%)` | `37,488.1 ms` (`37c`) | `$0.003813` (`$0.1411 / 37`) |
| `gemini-3.5-flash-lite` | Scored `case_36`–`case_58` (`n = 16`) | `16 / 16` | `29,843.8 / 1,698.6` | `0/16 (0.0%)` | `36,604.8 ms` (`16c`) | `$0.002748` |
| `gemini-3.1-flash-lite` (+ `3.1-flash-lite-preview` critic) | Scored `case_59`–`case_62` (`n = 4`, D411) | `4 / 4` | `22,107.0 / 738.0` | `0/4 (0.0%)` | `10,048.8 ms` (`4c`, `usage.jsonl`) | `$0.001879` (`~$0.001875/case`) |
| `gemini-3.1-flash-lite` (pure, no failover) | Scored `case_59`–`case_158` (`n = 79`) | `71 / 79` (`8` degraded) | `28,327.0 / 989.2` | `11/82` calls (`11/71` cases, `13.4%` calls) | `38,978.2 ms` (`67c`) | `$0.002421` |
| `gemini-3.1-flash-lite` -> `gemini-3-flash-preview` (mid-case failover) | Scored `case_160`–`case_161` (`n = 2`) | `2 / 2` | `39,389.0 / 1,425.5` | `1/3` calls (`1/2` cases) | `44,782.3 ms` (`2c`) | `$0.005369` |
| `gemini-3-flash-preview` (pure) | Scored `case_162`, `case_164` (`n = 2`) + `case_165`, `case_168` (`n = 2` deg) | `2 / 4` (`2` degraded) | `35,441.0 / 1,273.5` | `0/2 (0.0%)` | `115,040.1 ms` (`2c`) | `$0.006080` |
| `gemini-3.7-flash` (failover) | Scored `case_165`–`case_176` (`n = 5` traces w/ `3.7`) | `0 / 5` (`5` degraded) | `—` | `—` | `—` | `—` |

### Key Observations from Measured Partial Data

1. **Token & Cost Delta (`gemini-3.1-flash-lite` vs `gemini-3.5-flash-lite`)**:
   - On `case_59`–`case_62` (`n = 4`, immediately after enabling direct `submit_plan` in D411), `gemini-3.1-flash-lite` averaged `22,107` input / `738` output tokens (`$0.001879/case`, `~$0.001875/case` in D411) vs `$0.003813/case` (`$0.1411 / 37`) on `.cache/sample_g3_v2.csv` (`~48.9%` lower input tokens/case) and `$0.00365/case` (`$0.1352 / 37`) on the initial Gate G3 run `sample_g3_output.csv` (D409).
   - Across `case_59`–`case_164` (`83` traces total in `code/traces/`): `79` traces ran purely on `gemini-3.1-flash-lite` (+ `gemini-3.1-flash-lite-preview` critic; `71` clean at `28,327.0 in / 989.2 out`, `$0.002421/case`, and `8` degraded: `case_78`, `case_82`, `case_91`, `case_103`, `case_126`, `case_127`, `case_140`, `case_152`), `2` clean cases (`case_160`, `case_161`) failed over mid-case to `gemini-3-flash-preview` (combined `73` clean planner-`3.1` cases: `28,630.0 in / 1,001.1 out`, `$0.002502/case`), and `2` clean cases (`case_162`, `case_164`) ran purely on `gemini-3-flash-preview`. By comparison, `gemini-3.5-flash-lite` on `case_36`–`case_58` (`n = 16` clean) averaged `29,843.8 in / 1,698.6 out` (`$0.002748/case`).
2. **Critic Revision Rate**:
   - `gemini-3.5-flash-lite` had `0/37` (sample) and `0/16` (scored) critic revisions. Across the `73` clean planner-`3.1` cases (`71` pure `3.1` + `2` failover), the critic triggered `12` revision rounds across `85` critic calls (`14.1%` of critic calls) spanning `12` distinct cases (`16.4%` of clean cases; `11/82` calls across `11/71` cases on pure `3.1` alone), plus `8/79` degraded cases on pure `3.1`.
   - Because `sample_output.csv` golden accuracy has not yet been measured for `gemini-3.1-flash-lite` across all 37 sample cases, the switching rule cannot be finalized until a funded 37-case run completes.
3. **Cumulative `usage.jsonl` Uncached Spend Across All Models**:
   - `1,049` uncached calls recorded across `6` models totaling `$0.5533` at `main.py` rates (`gemini-3.5-flash-lite`: `498` uncached / `$0.2784`; `gemini-3.1-flash-lite`: `400` / `$0.1953`; `gemini-3.1-flash-lite-preview`: `91` / `$0.0208`; `gemini-3.7-flash`: `17` / `$0.0253`; `gemini-3-flash-preview`: `21` / `$0.0212`; `gemini-3.5-flash`: `22` / `$0.0122`).

---

## 4. Blocker & How to Run Model B Once Funded

All Free Tier Gemini models on `.env` have reached their daily RPD caps (`500 RPD` on `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` + `preview` combined; `20 RPD` on `gemini-3.5-flash`, `gemini-3-flash-preview`, `gemini-3.7-flash`, and `gemini-3.8-flash` — `limit: 20` observed directly in the 429 `RESOURCE_EXHAUSTED` failover log on `case_165`), and the tested OpenAI key returned `HTTP 429 insufficient_quota` (`credit_balance_exhausted`).

Once a funded API key (billed Gemini key, secondary GCP project key, Pair endpoint, or funded OpenAI key) is configured in `.env`, run the 37-case Model B comparison without re-running Model A (`~$0.07`–`$0.14` estimated spend, well under the `$3.00` cap) via:

```powershell
python scripts/compare_models.py --baseline-a C:\projects\Mizan\.cache\sample_g3_v2.csv --model-a gemini-3.5-flash-lite --model-b <model>
```

Or if running from scratch for a candidate model with the default Model A (`gemini-3.5-flash-lite`):

```powershell
python scripts/compare_models.py --model-b <model>
```
