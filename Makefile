.PHONY: install stage-a build-graph stage-b stage-c report clean

SEED ?= 42
N    ?= 250

install:
	uv sync || pip install -e .

stage-a:
	uv run python stage_a.py --concurrency 10

build-graph:
	uv run python build_graph.py --concurrency 10

stage-b:
	uv run python stage_b.py --seed $(SEED) --n $(N) --concurrency 4

stage-c:
	uv run python stage_c.py --seed $(SEED) --n $(N) --concurrency 4

report:
	uv run python report.py

clean:
	rm -rf data/
