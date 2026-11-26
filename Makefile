.PHONY: setup setup-ci lint format test check demo edge replay save-models bench-gen layout-probe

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
	uv run python scripts/layout_probe.py
