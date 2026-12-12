# Cross-Team Handoff Requests

| From | To | Request | Status |
| --- | --- | --- | --- |
| Team 0 | Team 1 | Produce `docs/data_findings.md` and `snapshot.build(case_id)` using frozen `mizan/schemas.py` | done (G1) |
| Team 0 | Team 3 | Populate `.cache/creative/` for all unique media assets and expose `inspect_creative` and `language_check` | done (G1) |
| Team 0 | Team 5 | Build `mizan/validators.py`, `scripts/no_hardcode_check.py`, `scripts/validate_output.py` | done (G1) |
| Team 1 | Team 2 | Handle 16 `net_value` cases missing `outcome_value_usd` (per-ad signed terms in `question`), 10 `net_value` cases with `incentive_cost_usd` + indivisible reservation rules, indivisible `"No partial placement"` `ad_limits.reason`, 73 uncapped `max_spend_usd=None` scopes, and `outcome.value=0` under `cost_per_outcome` | open (Wave 2) |
| Team 3 | Team 4 | Import `inspect_creative`, `language_check`, `get_video_segments_enriched`, `inspect_ab_test_isolation` from `mizan.creative` | open (Wave 2) |
| Team 5 | Team 4 & 6 | Call `mizan.validators.check(plan, snapshot)` before finalizing any `Plan`; write UTF-8 LF (`lineterminator="\n"`) compact JSON `output.csv` and verify with `scripts/validate_output.py` | open (Wave 2) |
