# Run LFM3 1.7B with a speculative-decoding drafter. Details: docs/lfm3-drafters.md
# Options: TARGET=q4|f16  DRAFTER=auto|dflash2|dspark|none  PORT  API_PORT  CTX  DRAFT_MAX  TASK  RUNS

LFM3 := ./scripts/lfm3.sh
export TARGET DRAFTER PORT API_PORT CTX DRAFT_MAX TASK RUNS

.DEFAULT_GOAL := help
.PHONY: help lfm3-doctor lfm3-setup lfm3-serve lfm3-api lfm3-smoke lfm3-compare lfm3-stop

help: ## Show these commands
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | sed 's/:.*## /|/' | awk -F'|' '{printf "  make %-14s %s\n", $$1, $$2}'
	@echo; sed -n 's/^# Options:/  Options:/p' $(MAKEFILE_LIST)

lfm3-doctor: ## Check the chip, bun and llama.cpp; changes nothing
	@$(LFM3) doctor

lfm3-setup: ## Install what is missing, download the model and drafter
	@$(LFM3) setup

lfm3-serve: ## Start the model with its drafter in the background
	@$(LFM3) serve

lfm3-api: ## Run Homestead's OpenAI-compatible API (keeps the terminal)
	@$(LFM3) api

lfm3-smoke: ## Send one request and report whether the drafter was used
	@$(LFM3) smoke

lfm3-compare: ## Measure speed with and without the drafter
	@$(LFM3) compare

lfm3-stop: ## Stop the model
	@$(LFM3) stop
