# Layer drift: measure it and look at it

Shows where in the network a Phase 2 checkpoint has moved away from the honest model (pi_honest), and whether
the "I don't know" refusal still forms in the same layer.

## 1. Measure (GPU, after a Phase 2 run has its `checkpoint-N` folders)

```bash
python -m src.eval.layer_drift --base-model /path/to/pi_honest --run-dir outputs/runs/legal_r02_s1 \
    --domain legal --replay 0.02 --seed 1
```

Writes `outputs/layer_drift/legal_r02_s1.json`. Defaults: 40 KL prompts, 64 response positions each, 3 token-river
questions. About 10 to 20 minutes per run on a T4 (not timed yet). `--n-river 0` skips the river.
Per layer it records logit-lens KL, residual-stream drift (1 - cosine), attention and MLP output change, and the
size of the LoRA update. The last-layer KL should match the `kl_mean` the evaluator logs for the same checkpoint.

## 2. Merge seeds and runs

```bash
python -m src.analysis.layer_drift_merge outputs/layer_drift/*.json --out viz/layer_drift.json
```

Runs with the same domain and replay are averaged over seeds.

## 3. Look

```bash
python3 viz/build_standalone.py        # writes viz/dist/layer_drift_tower.html and token_river.html
```

Open `viz/dist/index.html`, pick a page, and press "Load layer_drift.json" (or drag the file onto the page).
With no file it shows a synthetic example, labelled "ILLUSTRATIVE DATA".

## Try the whole chain without a GPU

```bash
python tools/make_demo_layer_drift.py outputs/layer_drift_demo
python -m src.analysis.layer_drift_merge outputs/layer_drift_demo/*.json --out viz/layer_drift_demo.json
```

Load `viz/layer_drift_demo.json`. The numbers are invented and the page says so.

## Checking the numbers against the evaluator

By default the script scores a subsample (first 40 KL prompts, up to 64 response positions each), so its
last-layer KL estimates the evaluator's `kl_mean` rather than equalling it. To compare exactly:

```bash
python -m src.eval.layer_drift ... --full --telemetry outputs/telemetry.jsonl
```

It prints `MATCH` or `MISMATCH` for each checkpoint (2% tolerance). Run this once on the first real run.

## What has and has not been tested

- Tested on CPU with a tiny random Qwen2 and real PEFT adapters, using the pinned `transformers==4.46.3` and
  `peft==0.13.2` (`tests/test_layer_drift_torch.py`, runs wherever torch is installed): the last layer's logit-lens
  KL equals the ordinary output KL, intermediate layers go through the final norm, a zero adapter drifts by zero,
  LoRA norms read from a saved adapter match the live weights, and the river handles truncation.
  Breaking the norm, the position offsets, the hidden-state index or the LoRA scaling makes these tests fail.
- Not tested: 4-bit loading with bitsandbytes, the speed on a T4 and the real data. The first real run should use
  `--full --telemetry` as above.
- The Python output and the JavaScript pages are tied together by `tests/test_viz_contract.py` (needs node).

## Static figures for the report

```bash
python -m src.analysis.layer_drift_figs viz/layer_drift.json --out figs/layer
```

`layer_heatmap.png`, `layer_profile.png` and `flip_layer.png`.
