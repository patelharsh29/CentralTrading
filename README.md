# Central Trading

An AI-assisted platform for conversational AI and personal trading automation, on web and iOS.

## Status

Early development: paper trading only.

## Structure

| Path | What |
|---|---|
| `backend/` | Python services: data ingestion, sentiment, ML signals, and the FastAPI app |
| `engine/` | C++20 backtesting and execution engine (no third-party dependencies) |
| `web/` | React + TypeScript web app |
| `ios/` | SwiftUI iOS app |
| `infra/` | Dockerfiles, Kubernetes manifests, Terraform (AWS) |
| `docs/architecture/` | Design notes: why each component is built the way it is |

## Quick start

Requirements: Python 3.12, Node 20+, CMake 3.20+ with a C++20 compiler, Xcode 16+ (for iOS).

```bash
cp .env.example .env     # add whatever keys you have; everything else falls back to offline mocks
make setup               # venv + backend deps + web deps + C++ engine build
make api                 # API on http://localhost:8000 (docs at /docs)
make web                 # web app on http://localhost:5173
```

iOS: open `ios/CentralTrading.xcodeproj` in Xcode and run it on a simulator while `make api` is running.

Full stack in Docker (Postgres/Timescale, Redis, API, workers, web): `make up`.

## Tests

```bash
make test                # C++ engine tests + backend test suite
```

## Contributing

This is a private project. Internal planning docs are intentionally excluded from version control (see `.gitignore`).
