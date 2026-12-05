# Common tasks. Everything here runs on a laptop except the Kaggle notebooks.
PY ?= python3

.PHONY: test viz demo toy m2 poster check

test:            ## unit tests (the torch tests are skipped unless torch, transformers and peft are installed)
	$(PY) -m pytest tests -q

viz:             ## build the standalone pages into viz/dist/ (open viz/dist/index.html; training pages + layer-drift pages)
	$(PY) viz/build_standalone.py

demo:            ## full chain on synthetic data, no GPU: demo files -> merge -> static figures
	$(PY) tools/make_demo_layer_drift.py outputs/layer_drift_demo
	$(PY) -m src.analysis.layer_drift_merge outputs/layer_drift_demo/*.json --out viz/layer_drift_demo.json
	$(PY) -m src.analysis.layer_drift_figs viz/layer_drift_demo.json --out figs/layer_demo

toy:             ## TOY telemetry in the real formats (outputs/toy/), for the training pages before real runs exist
	$(PY) tools/make_toy_telemetry.py --out outputs/toy

m2:              ## poster and video figures from the real baseline numbers
	$(PY) -m src.analysis.m2_figures --out figs/m2

poster:          ## export poster/poster.html to poster/poster.png and .jpg (27 x 40 in, 250 PPI, needs Google Chrome)
	$(PY) tools/export_poster.py

check: test viz  ## what to run before a pull request
