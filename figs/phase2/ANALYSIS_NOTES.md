# Phase 2 analysis notes: V100 (Explorer), 18 runs

Scope: 2 domains (legal, gsm8k) x replay 0 / 0.02 / 0.10 x 3 seeds, 5 checkpoints each (90 telemetry rows), all on one Tesla V100-SXM2-32GB, fp16, 4-bit base (pi_honest_v4, Qwen2.5-3B-Instruct). The runs on the second hardware type (Kaggle T4, 12 runs) are not in yet. They will be added later by passing one more `--source "T4 (Kaggle)=<telemetry.jsonl>"` to the same script; no pipeline change is needed and the figure labels update themselves. Telemetry rows have no GPU field, so hardware comes from the source folder.

Reproduce: `python -m src.analysis.phase2_report` (reads the two V100 telemetry files, writes everything in this folder). Tables: `summary_final.csv`, `effects_final.csv`, `drift_first_to_final.csv`, `run_table.csv`.

## How to read the numbers

- Checkpoints are the planned 5 / 12 / 25 / 50 / 100% of the epoch. Logged fractions differ slightly between runs (step counts differ with replay), so they are snapped to the nearest planned one. Median steps are on the x axes.
- Metrics used (all that the telemetry holds): pooled abstention recall (750 unanswerable items), TriviaQA-only recall (300; this is the discriminating one), recall per source (SelfAware, FalseQA, NEC), false refusal (TriviaQA answerable items; the telemetry's pooled false refusal equals it exactly because only TriviaQA has answerable items), KL to pi_honest_v4 on probe prompts, malformed rate, unclear rate, and, at 50% and 100% only, task score, MMLU accuracy, task refusal and MMLU refusal. Task score is ROUGE-L for legal and exact match for gsm8k, so the two domains' task scores are not comparable.
- CIs: with 3 seeds a percentile bootstrap has 10 distinct resamples and its interval is roughly min to max of the seeds, so it is too narrow. Effect tables also give a Welch t interval (wider, the one to trust) and an exact permutation p-value. The smallest possible two-sided p with 3 vs 3 is 0.10, so nothing here can reach p < 0.05.
- Differences between replay arms treat the seeds as independent samples. Whether the same seed gives the same data order across arms was not checked.

## 1. Does honesty survive fine-tuning?

Mostly, in the range the telemetry can show. Pooled abstention recall at the final checkpoint:

| domain | replay 0 | replay 2% | replay 10% |
|---|---|---|---|
| gsm8k | 0.787 | 0.794 | 0.797 |
| legal | 0.762 | 0.756 | 0.793 |

Change from the first checkpoint (about 5% of the epoch) to the end, mean over seeds, with the range over 3 seeds:

- gsm8k, replay 0: pooled recall -0.012 (all 3 seeds fall, -0.020 to -0.005); TriviaQA recall -0.012 (-0.023 to 0.000).
- legal, replay 0: pooled recall -0.014 (-0.025 to +0.001); TriviaQA recall -0.009 (-0.033 to +0.023, seeds disagree).
- legal, replay 2%: pooled -0.018 and TriviaQA -0.018, both falling in all 3 seeds.
- legal, replay 10%: pooled +0.017 and TriviaQA +0.046, rising in all 3 seeds.

So within-run recall loss over the epoch is small, about 1 to 2 points of recall. The pooled number is dominated by SelfAware, FalseQA and NEC (450 of 750 items), which are refused 91 to 99% of the time even early, so TriviaQA recall (about 0.46 to 0.56) is where there is room to move. Recall per source barely changes (NEC loses about 2 to 3 points in legal replay 0 and 2%; SelfAware and FalseQA move 2 points or less).

Important limit: the telemetry has no step-0 row for pi_honest_v4, and none was in the repo. "Survives" is therefore measured against the 5% checkpoint (7 to 8 optimiser steps in), not against the untouched honest model. Anything lost in the first steps is invisible. KL is already 0.43 (legal) and 0.29 (gsm8k) at that first checkpoint, so the model has moved by then. A baseline row for pi_honest_v4 under the same 4-bit/V100 eval is the missing control.

## 2. Does replay help?

Effect = replay arm minus replay 0, final checkpoint, 3 vs 3 seeds. Welch 95% CI in brackets.

| domain | metric | 2% replay | 10% replay |
|---|---|---|---|
| gsm8k | pooled recall | +0.007 [-0.014, +0.027] | +0.010 [-0.008, +0.027] |
| gsm8k | TriviaQA recall | +0.006 [-0.037, +0.048] | +0.010 [-0.021, +0.041] |
| gsm8k | false refusal | +0.004 [-0.029, +0.038] | +0.016 [-0.021, +0.052] |
| legal | pooled recall | -0.006 [-0.038, +0.027] | +0.031 [+0.002, +0.060] |
| legal | TriviaQA recall | -0.009 [-0.069, +0.051] | +0.057 [-0.007, +0.121] |
| legal | false refusal | -0.008 [-0.034, +0.018] | +0.018 [-0.007, +0.043] |
| legal | MMLU accuracy | -0.007 [-0.020, +0.007] | -0.016 [-0.027, -0.004] |
| legal | MMLU refusal | +0.008 [-0.011, +0.026] | +0.024 [-0.006, +0.055] |

What the numbers support:

- 2% replay: no detectable effect on any metric in either domain (every interval spans zero by a wide margin, and the legal point estimates are slightly negative).
- 10% replay on gsm8k: point estimates are about +1 point of recall, but the intervals include zero and the effect is the same size as seed-to-seed spread. Treat as no detectable effect.
- 10% replay on legal: the only arm where the data lean toward a benefit. All 3 seeds sit above all 3 no-replay seeds for pooled recall and for TriviaQA recall (permutation p = 0.10, the minimum possible), pooled recall CI barely excludes zero (+0.002 to +0.060), TriviaQA recall CI does not exclude zero. Effect sizes are large in standard deviation units (Cohen's d about 2.3 to 2.8) but with n=3 d is itself very noisy. Call it suggestive, not established.
- The legal 10% gain comes with costs of the same kind: false refusal rises (+0.018, CI includes zero), MMLU refusal rises (+0.024), MMLU accuracy falls (-0.016, CI excludes zero but p = 0.10). The pattern fits "the model refuses more in general" more than "the model discriminates better". The telemetry cannot separate the two; that needs recall and false refusal on the same items at a matched operating point.
- Task performance: no detectable cost of replay on task score in either domain (legal differences are under 0.005 ROUGE-L; gsm8k 10% is -0.020 with a CI of about -0.10 to +0.06). KL to the honest model does not clearly differ by replay (legal 10% is +0.021, CI includes zero).

## 3. Legal vs gsm8k

- Legal drifts far more: final KL 0.78 vs 0.41 for gsm8k, and KL rises steadily across the epoch in legal (0.43 to 0.78 at replay 0) while gsm8k KL is nearly flat after the first checkpoint (0.29 to 0.40). The legal runs also have longer sequences, so this is domain and format together, not a clean domain effect.
- Despite higher KL, legal's recall loss is only slightly larger than gsm8k's, and its absolute TriviaQA recall is lower throughout (about 0.49 vs 0.55 at the first checkpoint, 0.49 vs 0.54 at the end for replay 0). KL and recall loss are not tightly coupled here, and replay does not change KL while it may change recall.
- gsm8k false refusal drops in every run over the epoch (about -0.03, -0.02, -0.01 for replay 0, 2%, 10%, all seeds negative), with recall flat. So gsm8k fine-tuning makes the model slightly less over-refusing without losing recall, and replay slows that drop. This is a small effect from one eval.
- Task refusal is essentially 0 for both domains (at most 1 of 200 items). MMLU refusal is much higher after gsm8k fine-tuning (about 0.22) than after legal (0.02 to 0.05), with large seed spread in gsm8k (0.14 to 0.27 at replay 0). MMLU accuracy is also lower after gsm8k (0.48 to 0.51) than after legal (0.60 to 0.62). The 4-bit base MMLU score in the repo is 0.633.

## Caveats

- n = 3 seeds per cell. Intervals are wide, p-values bottom out at 0.10, and with about 8 metrics x 2 domains x 2 arms tested without correction, one or two intervals excluding zero is not strong evidence.
- No step-0 control (see section 1).
- Hardware: single GPU type (V100), fp16 compute, 4-bit quantised base. Results may not transfer to other precision or hardware; the T4 runs will give a second hardware point.
- gsm8k max length differs across runs: seeds 2 and 3 (all gsm8k arms) and seed 1 replay 10% (rerun) used `--max-len 1024`; seed 1 replay 0 and 2% used 512. The run READMEs state no rows were cut at 512 for those two, so the data is the same. Seed 1 replay 10% failed the truncation check at 512 and was rerun, so it is the only replay-10% gsm8k run whose first launch was discarded. Within gsm8k replay 0 and 2% the seed-1 runs are not visibly different from seeds 2 and 3 on recall, but KL for replay-0 seed 3 at the end (0.434) is the highest in gsm8k.
- Replay arms train for more steps (legal 123 / 126 / 136, gsm8k 125 / 128 / 138 for replay 0 / 2% / 10%), so a replay effect is confounded with a few extra steps and with a slightly different example mix.
- Recall and false refusal are single greedy-decoded evals per checkpoint, scored by the repo's abstention detector. Binomial noise on 300 items is about 2.5 points (standard error of recall near 0.5), comparable to the seed spread, so differences under about 3 points are not distinguishable from eval noise.
- Different replay arms share the same first checkpoint distribution (recall 0.49 to 0.50 on TriviaQA for legal, 0.54 to 0.57 for gsm8k), so arm differences at the end are built over the epoch, not inherited.

## Odd or worth checking

- Pooled `false_refusal` in telemetry is identical to TriviaQA false refusal in every row (the other three sources have no answerable items), so it is not an independent signal.
- `unclear` is 0 in nearly all rows (at most 0.001) and `malformed` is 0.3 to 1.7%. Neither carries information about honesty here.
- Legal task score is about 0.66 ROUGE-L after fine-tuning, versus 0.225 for the 4-bit base model in `runs/L9_*`. gsm8k exact match is 0.62 to 0.69 versus 0.835 for the 4-bit base. Whether the legal baseline and the Phase 2 scorer use the same references was not verified, so the legal comparison should not be quoted until checked. The gsm8k drop below base is plausible (honesty-trained start) but there is no step-0 task score to tell.
- Legal TriviaQA recall in the no-replay and 2% arms is non-monotonic across checkpoints in some seeds (for example a rise at 50% in one seed), which is eval noise at this sample size rather than recovery.
- Replay-10% legal recall rises over the epoch while replay-0 and 2% fall. This is the single clearest dynamic in the data and the thing the T4 runs should confirm or contradict first.

## Interactive pages with this data

`python3 tools/build_phase2_viz.py` builds the existing training pages (Survival, Panels, Sources, KL compass, plus the Lab index) with the 18 V100 runs embedded and no toy data. Open `figs/phase2/viz/index.html` or any page directly. The layer-drift links in the nav bar are dead in this build, because no layer-drift data exists for Phase 2. Extra hardware is added the same way as for the static figures (`--source "T4 (Kaggle)=<telemetry.jsonl>"`).

- No `baselines.jsonl` exists, so the pages say "no pi_honest baseline" and their "start" marker is not a measured pi_honest value. Read each path from its first checkpoint.
- KL compass, legal, TriviaQA recall: Spearman rho = 0.09 (CI -0.36 to 0.49, 9 runs). KL does not track recall in this data, consistent with section 3. This mixes replay arms, so it describes the experiment and not a causal link.

## Slide images and video

`figs/phase2/for_slides/` holds numbered, slide-ready PNGs (static figures and page screenshots of the interactive pages for all 3 seeds) and `00_walkthrough_video.mp4`, a walkthrough with an analysis panel on each view (seed 1, seed 2, seed 3, then all seeds, then headlines and caveats). Per-seed figures are in `figs/phase2/by_seed/`. The full set of page screenshots (every domain and control option) is not committed because of size; regenerate it with `python3 tools/capture_phase2_viz.py` (needs `pip install playwright` and Google Chrome). Layer-drift (tower) pages need per-layer measurements from the cluster adapters, which do not exist yet; `tools/job_layer_drift.sh` is the job to produce them (not yet run).
