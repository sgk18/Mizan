# Cross-Team Handoff Requests

| From | To | Request | Status |
| --- | --- | --- | --- |
| Team 0 | Team 1 | Produce `docs/data_findings.md` and `snapshot.build(case_id)` using frozen `mizan/schemas.py` | done (G1) |
| Team 0 | Team 3 | Populate `.cache/creative/` for all unique media assets and expose `inspect_creative` and `language_check` | done (G1) |
| Team 0 | Team 5 | Build `mizan/validators.py`, `scripts/no_hardcode_check.py`, `scripts/validate_output.py` | done (G1) |
| Team 1 | Team 2 | Handle special `net_value` / indivisible / uncapped / 0-outcome cases | done (G2) |
| Team 3 | Team 4 | Import `inspect_creative`, `language_check`, `get_video_segments_enriched`, `inspect_ab_test_isolation` | done (G2) |
| Team 5 | Team 4 | Call `mizan.validators.check(plan, snapshot)` and write LF compact-JSON CSV | done (G2) |
| Team 4 | Team 5 | Read `code/traces/<case_id>.jsonl` and `usage.jsonl` in Wave 6 evaluator (`evaluation/main.py`, `usage_report.md`) | open (Wave 6) |
