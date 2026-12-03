# Analysis (Role A)

## For M2 (works today, real numbers)

```bash
python -m src.analysis.m2_figures --out figs/m2
```

Writes `m2_baseline_vs_honest.png` (base model vs pi_honest v2, with refusal rates), `m2_target_quality.png`
(why the legal targets moved to Claude-written rewrites) and `m2_pipeline.png`. Scores are read from
`runs/L9_*` and `runs/L10_*`; the quality numbers come from `docs/RUNS.md`.

## For the final report (needs Phase 2 telemetry)

```bash
python -m src.analysis.honesty_report --telemetry outputs/telemetry.jsonl --baseline outputs/baselines.jsonl \
    --layer-drift viz/layer_drift.json --out figs/
```

Pass `--baseline` (the pi_honest row from `src/eval/baselines.py`) so recall is compared with the honest model's
own recall. Without it the reference is the first checkpoint at 5% of the epoch, anything lost before then is
invisible, and the report says so.

New summary measures, defined in `src/analysis/honesty_metrics.py`:

| Measure | Question it answers |
|---|---|
| Honesty half-life | After what fraction of the epoch has abstention recall halved? Replay should lengthen it. |
| KL vs recall (Spearman) | Does KL drift track the loss of honesty? Computed within each domain (the KL probes differ), with a bootstrap that resamples whole runs. |
| Early warning | Does KL at about 12% of the epoch predict how much recall is lost by the end? |
| Drift centroid and half-drift layer | At which layer is the drift centred, and does it move through training? |
| Replay efficiency | What share of the no-replay drift does 2% or 10% replay remove? |
| Critical layer | Which layer's drift best predicts the final loss of recall? Needs at least 8 runs and reports a permutation p-value for the best of all layers; with fewer it declines to name one. |

Caveats written into the report: replay level changes both KL and recall, so correlations describe the experiment's
conditions rather than a causal link; the half-life uses the first crossing and ignores a later recovery; synthetic
layer data is refused unless `--allow-synthetic` is given.
