# Mizan Model Comparison (`docs/model_comparison.md`)

## 1. Comparison Protocol & Rules

- **Benchmark**: 37 sample requests (`dataset/sample_marketing_requests.csv`) scored against `dataset/sample_output.csv` via `scripts/scoreboard.py` and `mizan/validators.py`.
- **Fixed Creative Cache**: `--creative-offline` keeps `C:\projects\Mizan\.cache\creative` (`84` unique precomputed VLM asset descriptions) fixed across runs so model comparisons isolate Planner/Critic performance without re-running VLM extraction.
- **Comparison Budget Cap**: `$3.00` (`--budget-cap 3.0`), enforced before launching a model run (via `main.py` pricing rates) and at runtime via `MIZAN_COST_CAP_USD`.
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
| `gemini-3.5-flash-lite` | Sample Gate G3 v2 (`n = 37`) | `37 / 37` | `43,282.4 / 1,890.9` | `0/37 (0.0%)` | `37,488.1 ms` (`37c`) | `$0.003813` |
| `gemini-3.5-flash-lite` | Scored `case_36`–`case_58` (`n = 16`) | `16 / 16` | `29,843.8 / 1,698.6` | `0/16 (0.0%)` | `36,604.8 ms` (`16c`) | `$0.002748` |
| `gemini-3.1-flash-lite` (+ `3.1-flash-lite-preview` critic) | Scored `case_59`–`case_62` (`n = 4`, D411) | `4 / 4` | `22,107.0 / 738.0` | `0/4 (0.0%)` | `10,048.8 ms` (`4c`, `usage.jsonl`) | `$0.001879` (`~$0.001875/case`) |
| `gemini-3.1-flash-lite` (+ `3.1-flash-lite-preview` critic) | Scored `case_59`–`case_164` (`n = 81`) | `73 / 81` (`8` degraded) | `28,630.0 / 1,001.1` | `12/85 (14.1%)` | `39,146.4 ms` (`69c`) | `$0.002502` |
| `gemini-3-flash-preview` | Scored failover (`n = 4`) | `2 / 4` (`2` degraded) | `35,441.0 / 1,273.5` | `0/2 (0.0%)` | `115,040.1 ms` (`2c`) | `$0.006080` |
| `gemini-3.7-flash` | Scored failover (`n = 4`) | `0 / 4` (`4` degraded) | `—` | `—` | `—` | `—` |

### Key Observations from Measured Partial Data

1. **Token & Cost Delta (`gemini-3.1-flash-lite` vs `gemini-3.5-flash-lite`)**:
   - On `case_59`–`case_62` (`n = 4`, immediately after enabling direct `submit_plan` in D411), `gemini-3.1-flash-lite` averaged `22,107` input / `738` output tokens (`$0.001879/case` vs `$0.003813/case` on the 37-case baseline and `$0.00365/case` on the initial G3 run — `~45%–49%` lower input tokens/case).
   - Across the larger `n = 73` clean scored cohort (`case_59`–`case_164`), `gemini-3.1-flash-lite` averaged `28,630.0` input / `1,001.1` output tokens (`$0.002502/case`) vs `29,843.8` input / `1,698.6` output tokens (`$0.002748/case`) for `gemini-3.5-flash-lite` on `case_36`–`case_58` (`n = 16`).
2. **Critic Revision Rate**:
   - `gemini-3.5-flash-lite` had `0/37` (sample) and `0/16` (scored) critic revisions, whereas `gemini-3.1-flash-lite` triggered `12/85` (`14.1%`) critic revision steps across the `73` clean scored cases (`case_59`–`case_164`) and `8/81` degraded cases.
   - Because `sample_output.csv` golden accuracy has not yet been measured for `gemini-3.1-flash-lite` across all 37 sample cases, the switching rule cannot be finalized until a funded 37-case run completes.
3. **Cumulative `usage.jsonl` Uncached Spend Across All Models**:
   - `1,049` uncached calls recorded across `6` models totaling `$0.5533` at `main.py` rates (`gemini-3.5-flash-lite`: `498` uncached / `$0.2784`; `gemini-3.1-flash-lite`: `400` / `$0.1953`; `gemini-3.1-flash-lite-preview`: `91` / `$0.0208`; `gemini-3.7-flash`: `17` / `$0.0253`; `gemini-3-flash-preview`: `21` / `$0.0212`; `gemini-3.5-flash`: `22` / `$0.0122`).

---

## 4. Blocker & How to Run Model B Once Funded

All Free Tier Gemini models on `.env` have reached their daily RPD caps (`500 RPD` on `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` + `preview` combined; `20 RPD` on `gemini-3.5-flash`, `gemini-3-flash-preview`, and `gemini-3.7-flash`), and the tested OpenAI key returned `HTTP 429 insufficient_quota` (`credit_balance_exhausted`).

Once a funded API key (billed Gemini key, secondary GCP project key, Pair endpoint, or funded OpenAI key) is configured in `.env`, run the 37-case Model B comparison without re-running Model A (`~$0.07`–`$0.14` estimated spend, well under the `$3.00` cap) via:

```powershell
python scripts/compare_models.py --baseline-a C:\projects\Mizan\.cache\sample_g3_v2.csv --model-a gemini-3.5-flash-lite --model-b <model>
```

Or if running from scratch for a candidate model with the default Model A (`gemini-3.5-flash-lite`):

```powershell
python scripts/compare_models.py --model-b <model>
```
