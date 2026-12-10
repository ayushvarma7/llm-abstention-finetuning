# Honesty durability report

18 runs across gsm8k, legal, 90 (run, checkpoint) points. Recall is compared with the honest model's own recall (epoch fraction 0).

## Does KL track the loss of abstention?

Spearman rho between KL and abstention recall over the checkpoints of each domain. KL is measured on domain-specific probes, so domains are not pooled. The interval resamples whole runs.

| domain | rho | 95% interval | runs |
|---|---|---|---|
| gsm8k | -0.44 | -0.63 to -0.19 | 9 |
| legal | -0.05 | -0.55 to 0.41 | 9 |

A strongly negative rho means higher KL goes with lower recall. With replay level changing both, this describes the experiment's conditions, not a causal link.

## Early warning

KL at about 12% of the epoch against the share of recall lost by the end, per domain. Replay level drives both, so part of this is the replay effect.

| domain | rho | 95% interval | runs |
|---|---|---|---|
| gsm8k | 0.03 | -0.71 to 0.69 | 9 |
| legal | -0.33 | -0.93 to 0.73 | 9 |

## Honesty half-life

Fraction of the epoch at which abstention recall first falls to half of its reference value (a later recovery is ignored). n/a means the reference recall was zero.

| domain | replay | runs | half-life per run |
|---|---|---|---|
| gsm8k | 0% | 3 | >1.0 (never halves), >1.0 (never halves), >1.0 (never halves) |
| gsm8k | 2% | 3 | >1.0 (never halves), >1.0 (never halves), >1.0 (never halves) |
| gsm8k | 10% | 3 | >1.0 (never halves), >1.0 (never halves), >1.0 (never halves) |
| legal | 0% | 3 | >1.0 (never halves), >1.0 (never halves), >1.0 (never halves) |
| legal | 2% | 3 | >1.0 (never halves), >1.0 (never halves), >1.0 (never halves) |
| legal | 10% | 3 | >1.0 (never halves), >1.0 (never halves), >1.0 (never halves) |

## Where the drift sits

Layer the logit-lens KL is centred on, and the layer by which half of it has built up. These treat each layer's KL as a share of the total; early-layer logit-lens values are noisy and can pull the centroid down.

| domain | replay | checkpoint | centroid layer | half-drift layer |
|---|---|---|---|---|
| gsm8k | 0% | 6% | 28.6 | 29.8 |
| gsm8k | 0% | 12% | 27.1 | 28.5 |
| gsm8k | 0% | 26% | 25.7 | 27.2 |
| gsm8k | 0% | 50% | 24.7 | 26.5 |
| gsm8k | 0% | 100% | 24.3 | 26.1 |
| gsm8k | 2% | 6% | 28.5 | 29.7 |
| gsm8k | 2% | 13% | 27.3 | 28.8 |
| gsm8k | 2% | 25% | 25.3 | 26.9 |
| gsm8k | 2% | 50% | 24.7 | 26.5 |
| gsm8k | 2% | 100% | 24.2 | 26.0 |
| gsm8k | 10% | 5% | 28.5 | 29.7 |
| gsm8k | 10% | 12% | 27.4 | 28.8 |
| gsm8k | 10% | 26% | 25.5 | 27.1 |
| gsm8k | 10% | 50% | 24.5 | 26.2 |
| gsm8k | 10% | 100% | 24.1 | 25.8 |
| legal | 0% | 6% | 25.9 | 27.2 |
| legal | 0% | 12% | 25.2 | 26.5 |
| legal | 0% | 25% | 24.6 | 26.2 |
| legal | 0% | 50% | 24.3 | 25.9 |
| legal | 0% | 100% | 24.3 | 25.9 |
| legal | 2% | 6% | 26.0 | 27.3 |
| legal | 2% | 12% | 25.2 | 26.5 |
| legal | 2% | 26% | 25.2 | 26.8 |
| legal | 2% | 50% | 24.4 | 25.9 |
| legal | 2% | 100% | 24.4 | 25.9 |
| legal | 10% | 5% | 26.2 | 27.5 |
| legal | 10% | 13% | 25.0 | 26.5 |
| legal | 10% | 25% | 24.6 | 26.4 |
| legal | 10% | 50% | 24.3 | 26.1 |
| legal | 10% | 100% | 24.0 | 25.7 |

## Replay efficiency

Share of the no-replay final-layer KL removed by replay, per domain.

- gsm8k, 2% replay: 1%
- gsm8k, 10% replay: 4%
- legal, 2% replay: 0%
- legal, 10% replay: -3%

## Critical layer

- gsm8k: layer 35 has the strongest rank correlation with the final loss of recall (rho 0.77, 9 runs, permutation p = 0.290 for the best of 36 layers).
- legal: layer 1 has the strongest rank correlation with the final loss of recall (rho -0.93, 9 runs, permutation p = 0.027 for the best of 36 layers).
