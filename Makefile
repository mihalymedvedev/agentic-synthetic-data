.PHONY: setup setup-ci lint format test check verify demo edge replay save-models bench-gen layout-probe

setup:            ## full Mac environment (all extras)
	uv sync --all-extras

setup-ci:         ## what CI installs: core + dev tools, no models
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest -q

check: lint test

# The reports that read no model, rebuilt from evidence/runs, the published copy of the logs and
# stored results, in place of the local runs/ (ASD_RUNS_DIR, src/agentic_synth/config.py). The
# check is git's, against the index: changes in reports/ that are not staged would fail it too,
# so it asks for them to be staged first.
FROM_EVIDENCE = ASD_RUNS_DIR=evidence/runs uv run python

verify:           ## rebuild eight reports and the agents' own from evidence/; fails if a byte of reports/ changes
	@git diff --quiet reports/ || { echo "verify: reports/ has changes that are not staged: stage or commit them first"; exit 1; }
	$(FROM_EVIDENCE) scripts/agent_cost.py > /dev/null
	$(FROM_EVIDENCE) scripts/matched_recall.py > /dev/null
	$(FROM_EVIDENCE) scripts/val_report.py > /dev/null
	$(FROM_EVIDENCE) scripts/improve_run.py report > /dev/null
	$(FROM_EVIDENCE) scripts/rounds_run.py report > /dev/null
	$(FROM_EVIDENCE) scripts/blind_report.py > /dev/null
	$(FROM_EVIDENCE) scripts/uncertainty_report.py > /dev/null
	$(FROM_EVIDENCE) scripts/tune_run.py report --no-chart > /dev/null
	git diff --exit-code reports/
	@echo "verify: reports/ is what evidence/ gives, byte for byte"

demo:             ## the bear/panda edge model (weights/ or runs/edge/) on six test images, or IMAGES=<folder> -> runs/demo/demo.jpg
	uv run python scripts/demo.py $(if $(IMAGES),--images $(IMAGES))

edge:             ## ONNX FP32 / INT8 export, accuracy and latency -> reports/edge.md
	uv run --extra export python scripts/edge_export.py

replay:           ## figures drawn from the agents' logs -> reports/figures/loop/, tune_replay.gif
	uv run python scripts/agent_loop_figure.py
	uv run python scripts/tune_replay.py

save-models:      ## quantize generators once and save them under models/
	./scripts/save_models.sh z-image-turbo flux3-klein

bench-gen:        ## seconds/image and peak memory for the generators on this Mac
	uv run asd-bench-gen --models z-image-turbo flux3-klein --sizes 512 768 --n 4

layout-probe:     ## IoU between the box in the FLUX 3 prompt and where OWLv2 finds the object
	uv run python scripts/archive/layout_probe.py
