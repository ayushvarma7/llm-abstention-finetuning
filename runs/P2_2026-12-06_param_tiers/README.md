# Phase 2, Param's tier runs

6 runs x 5 checkpoints = 30 telemetry rows, in the same `telemetry.jsonl` format as the other Phase 2 folders.

- `telemetry_param_tier1.jsonl`: legal_r00_s2, gsm8k_r00_s1 (no replay).
- `telemetry_param_tier2.jsonl`: legal_r02_s3, legal_r10_s2, gsm8k_r02_s2, gsm8k_r10_s3 (2% and 10% replay).
- Base model: pi_honest_v4. Hardware is not recorded in the rows.
- These run ids also exist in the V100 folders, but the numbers differ (for example legal_r00_s2 final abstention recall 0.753 here, 0.777 on V100). Keep this folder as its own source; do not merge it into the V100 telemetry, since the viz pages key runs by run_id.

Pages with this data preloaded:

    python3 tools/build_phase2_viz.py --source "Param tiers=runs/P2_2026-12-06_param_tiers/telemetry_param_tier1.jsonl" \
        --source "Param tiers=runs/P2_2026-12-06_param_tiers/telemetry_param_tier2.jsonl" --out figs/phase2/viz_param
