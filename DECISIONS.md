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
