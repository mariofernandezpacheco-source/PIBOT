SHELL := /bin/bash
.ONESHELL:

ifneq (,$(wildcard .env))
include .env
export
endif

PY := poetry run python

.PHONY: help
help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-22s\033[0m %s\n", $$1, $$2}'

.PHONY: install
install: ## Instala deps con Poetry y hooks pre-commit
	poetry install --with dev
	poetry run pre-commit install

.PHONY: fmt lint check
fmt: ## Black
	poetry run black .
lint: ## Ruff
	poetry run ruff check .
check: ## Ruff + Black (check)
	poetry run ruff check .
	poetry run black --check .

.PHONY: prep
prep: ## Descarga/prepara datos
	$(PY) 01_data_download.py --timeframe $(TIMEFRAME) --tickers "$(TICKERS)" --data-dir "$(DATA_DIR)"

.PHONY: cv
cv: ## Cross-validation temporal
	$(PY) 03_time_series_cv.py --timeframe $(TIMEFRAME) --tickers "$(TICKERS)"

.PHONY: train
train: ## Entrenamiento principal
	$(PY) 04_model_training.py --timeframe $(TIMEFRAME) --tickers "$(TICKERS)"

.PHONY: backtest
backtest: ## Backtest con TP/SL/EOD
	$(PY) engine/run_backtest.py --timeframe $(TIMEFRAME) --tickers "$(TICKERS)" --tp_pct $(TP_PCT) --sl_pct $(SL_PCT) $(if $(EOD_FLATTEN),--eod_flatten,)

.PHONY: worker
worker: ## Bot worker (paper/live)
	$(PY) 05_bot_worker.py --timeframe $(TIMEFRAME) --tickers "$(TICKERS)"

.PHONY: dash
dash: ## Dashboard Streamlit
	poetry run streamlit run 06_dashboard.py --server.port $(PORT)

.PHONY: all fast qa
all: prep cv train backtest ## Pipeline completo
fast: train backtest ## Entrena + backtest
qa: fmt lint check ## Calidad de código
