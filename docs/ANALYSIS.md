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

## Training visualizations (interactive, reads telemetry.jsonl)

Four pages in `viz/`, next to the layer-drift pages, all reading the agreed telemetry format directly:

| Page | What it shows |
|---|---|
| `survival.html` | Abstention recall against the share of the epoch, one line per replay level (mean of seeds, seed range shaded), starting at π_honest, with prompted and base baselines. Half-life and share of π_honest recall kept per replay level. H1 is read on TriviaQA (default); pooled and each source are one click away. |
| `telemetry_panels.html` | Recall, false refusal, KL and task refusal side by side (task score, MMLU, malformed on request), one y-axis each, one shared x. Hovering one panel reads the same checkpoint in all of them. |
| `source_heatmap.html` | Recall per eval source and replay level at every checkpoint, or the change from π_honest. Shows how the pooled number hides the TriviaQA loss. |
| `kl_compass.html` | Each run's path in KL against recall, Spearman ρ with a bootstrap over whole runs, and the early-warning view (KL at 12% against recall lost by the end). |

Load `outputs/telemetry.jsonl` with `outputs/baselines.jsonl` (and `outputs/task_leakage.jsonl` for step-0 task refusal) through the
page's file button or by dropping them on it. Every page has Play (animates training), Save PNG (redrawn at 4x for the poster),
Record video (one play-through as WebM, for the M2 video), a table view with CSV download, keyboard access and light/dark themes.

Until real runs exist, the pages show toy data in the same format, and every chart is stamped TOY DATA on the canvas itself,
so a screenshot or export can never pass as a result. `make toy` writes toy files through `src.phase2_utils.make_row`
(`tools/make_toy_telemetry.py`), and `tests/test_telemetry_viz.py` runs the page's loader under node on them, so a schema
change on either side fails `make test`. Fields read: the agreed schema plus `by_source` (per-source recall) and
`task_refusal` (the telemetry update; `task_refusal_rate` is accepted too). Logged fractions (step / total) are snapped to
the planned 5 / 12 / 25 / 50 / 100% so seeds line up; tooltips show the exact steps.

## M2 poster

`poster/poster.html` is the 40 x 27 in layout (introduction and objectives; method, pipeline, progress and team;
results and next steps). `make poster` renders it with headless Chrome to `poster/poster.png` and `poster/poster.jpg`
at 10000 x 6750 px (250 PPI), under the 15 MB limit. It uses measured numbers only (L9, L10, the legal target review,
the v4 gate). The two dashed slots are for the Phase 2 survival figure and a viewer screenshot once Tier 1 telemetry exists.
