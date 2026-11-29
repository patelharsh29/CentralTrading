# Central Trading developer commands.  `make help` lists them.
PY      := .venv/bin/python
PIP     := .venv/bin/pip

.PHONY: help setup engine test test-backend test-engine api worker web ios up down

help:
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

setup: ## Create the Python venv, install backend + web deps, build the engine
	test -d .venv || python3.12 -m venv .venv
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -e "backend[dev]"
	$(MAKE) engine
	if [ -d web ]; then cd web && npm install; fi

engine: ## Build the C++ engine (engine/build/ct_engine)
	cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
	cmake --build engine/build -j

test: test-engine test-backend ## Run every test suite

test-engine:
	./engine/build/ct_tests

test-backend:
	cd backend && ../$(PY) -m pytest -q

api: ## Run the API with auto-reload on :8000
	cd backend && ../$(PY) -m central_trading.api

worker: ## Run the strategy rebalancing worker
	cd backend && ../$(PY) -m central_trading.worker

web: ## Run the web app dev server on :5173
	cd web && npm run dev

ios: ## Build the iOS app for the simulator
	xcodebuild -project ios/CentralTrading.xcodeproj -scheme CentralTrading \
	  -destination 'platform=iOS Simulator,name=iPhone 17 Pro' -quiet build

up: ## Full stack in Docker (Postgres/Timescale, Redis, API, workers)
	docker compose up --build -d

down:
	docker compose down
