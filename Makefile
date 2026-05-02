.PHONY: install stage-a build-graph stage-b stage-c report eval eval-smoke clean \
        analysis-all analysis-load analysis-stats analysis-structural \
        analysis-temporal analysis-hetero analysis-viz

SEED         ?= 42
N            ?= 250
FORCE        ?=
COMPLETE_ONLY ?=
MIN_YEAR     ?=
LIMIT        ?=
MODEL        ?=

# seed = 42, 123, 456
install:
	uv sync || pip install -e .

stage-a:
	uv run python stage_a.py --concurrency 20

build-graph:
	uv run python build_graph.py --concurrency 20

stage-b:
	uv run python stage_b.py --seed $(SEED) --n $(N) --concurrency 20 $(if $(FORCE),--force,)

stage-c:
	uv run python stage_c.py --seed $(SEED) --n $(N) --concurrency 20 $(if $(FORCE),--force,) $(if $(COMPLETE_ONLY),--complete-only,)

report:
	uv run python report.py

eval-smoke:
	uv run python eval/run.py --limit 3 $(if $(MIN_YEAR),--min-year $(MIN_YEAR),) $(if $(MODEL),--model $(MODEL),)

eval:
	uv run python eval/run.py $(if $(MIN_YEAR),--min-year $(MIN_YEAR),) $(if $(LIMIT),--limit $(LIMIT),) $(if $(MODEL),--model $(MODEL),)

clean:
	rm -rf data/

# ---------------------------------------------------------------------------
# Graph analysis
# ---------------------------------------------------------------------------

analysis-load:
	uv run python -m analysis.load --refresh

analysis-stats:
	uv run python -m analysis.stats.overview
	uv run python -m analysis.stats.components
	uv run python -m analysis.stats.degree

analysis-structural:
	uv run python -m analysis.structural.homophily
	uv run python -m analysis.structural.hubs
	uv run python -m analysis.structural.communities

analysis-temporal:
	uv run python -m analysis.temporal.backward_audit
	uv run python -m analysis.temporal.evolution
	uv run python -m analysis.temporal.revocation

analysis-hetero:
	uv run python -m analysis.heterogeneous.bipartite

analysis-viz:
	uv run python -m analysis.viz.interactive

analysis-all: analysis-stats analysis-structural analysis-temporal analysis-hetero analysis-viz
	@echo
	@echo "Done. See analysis/REPORT.md for the synthesis."
	@echo "Open analysis/outputs/interactive/precedent_giant.html in a browser to explore."
