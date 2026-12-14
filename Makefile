# VoC v68 token-level stop controller. `make help` lists the targets.
PY      ?= python3
RES_DIR ?=
OUT     ?= results/my_run.json
MODEL   ?= Qwen/Qwen3-0.6B
DEMO    ?= /tmp/voc_demo_bank

.PHONY: help install-cpu install-gpu test test-legacy demo table figure bench reproduce export smoke clean

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*## /\t/' | expand -t 16

install-cpu:     ## CPU-only dependencies (train / evaluate / tests / figures)
	$(PY) -m pip install -r requirements-cpu.txt

install-gpu:     ## full dependencies incl. torch + transformers (online inference, data collection)
	$(PY) -m pip install -r requirements.txt

test:            ## unit + integration tests of the v68 pipeline (CPU, ~10 s)
	$(PY) -m pytest tests/v68

test-legacy:     ## the older course-project test suite (needs the full checkout; 3 files need torch)
	$(PY) -m pytest tests --ignore=tests/v68

demo:            ## end-to-end CPU demo on a synthetic bank: train_eval -> table -> export
	$(PY) scripts/make_synthetic_bank.py $(DEMO)
	cd scripts && VOC_DATA=$(DEMO) VOC_COHORTS=cohort.jsonl PCADIM=8 LAMS="0.05 0.2 0.4" $(PY) train_eval.py $(DEMO) $(DEMO)/ref.json $(DEMO)/out.json
	cd scripts && $(PY) make_table.py $(DEMO)/out.json --model "synthetic demo"
	cd scripts && VOC_DATA=$(DEMO) VOC_COHORTS=cohort.jsonl PCADIM=8 LAMS="0.05 0.2 0.4" $(PY) export_policy.py $(DEMO) $(DEMO)/out.json $(DEMO)/voc_v68_controller.npz

table:           ## Markdown table of the committed Qwen3-0.6B development results
	cd scripts && $(PY) make_table.py ../results/dev_qwen3_0.6b.json --model "Qwen3-0.6B"

figure:          ## accuracy-token figure -> figures/dev_tradeoff.png
	cd scripts && $(PY) plot_results.py

bench:           ## CPU cost of the decision rule
	cd scripts && $(PY) benchmark_policy.py

reproduce:       ## cross-fitted training + evaluation from a bank of exits: make reproduce RES_DIR=/path/to/exits
	@test -n "$(RES_DIR)" || (echo "set RES_DIR=<output of collect_exits.py>"; exit 2)
	cd scripts && PCADIM=64 $(PY) train_eval.py $(abspath $(RES_DIR)) ../data/original70_5090.json $(abspath $(OUT))
	cd scripts && $(PY) make_table.py $(abspath $(OUT)) --model "Qwen3-0.6B"

export:          ## export deployable weights from RES_DIR + OUT (writes model_new/)
	@test -n "$(RES_DIR)" || (echo "set RES_DIR=<output of collect_exits.py>"; exit 2)
	mkdir -p model_new && cd scripts && PCADIM=64 $(PY) export_policy.py $(abspath $(RES_DIR)) $(abspath $(OUT)) ../model_new/voc_v68_controller.npz
	cp $(RES_DIR)/pca.pt model_new/

smoke:           ## GPU: run the controller on one question
	cd scripts && $(PY) voc_controller.py --model $(MODEL) --weights ../model --mode balanced --question "A store sells 3 pens for \$$2. How much do 12 pens cost?"

clean:           ## remove caches and demo outputs
	rm -rf $(DEMO) .pytest_cache tests/v68/__pycache__ scripts/__pycache__
