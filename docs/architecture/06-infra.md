# Infrastructure

## Three ways to run it

| Mode | Command | What runs |
|---|---|---|
| Local dev | `make setup && make api` (+ `make web`) | SQLite, in-process event bus, real or mock providers from `.env` |
| Local stack | `make up` (Docker) | TimescaleDB, Redis (event bus), API, rebalancer, sentiment worker; `--profile kafka` adds Redpanda |
| AWS | `terraform apply` in `infra/terraform`, then `kubectl apply -k infra/k8s/base` | EKS, RDS Postgres, ElastiCache Redis, optional MSK, ECR |

## Why these pieces

- **One backend image** (`infra/docker/api.Dockerfile`) contains the API, the
  workers, and the compiled C++ engine. A multi-stage build compiles the
  engine and **runs its tests during the image build**, so a broken engine
  can't ship. Workers are the same image with a different command, which
  avoids version skew between the API and the code it schedules.
- **Postgres as the system of record.** Accounts, strategies, orders, bars,
  and news live in one transactional store. TimescaleDB hypertables are used
  when the extension exists. RDS doesn't offer it, so the app falls back to
  plain tables automatically. Use Timescale Cloud if hypertables matter at
  scale.
- **Redis Streams before Kafka.** Consumer groups and at-least-once delivery
  cover the event volume of a young product with no extra infrastructure.
  The `EventBus` interface already has a Kafka adapter, and MSK Serverless
  is one Terraform flag (`enable_msk`). Switching is `EVENT_BUS=kafka`.
- **EKS** because the plan calls for Kubernetes and it scales API pods on
  CPU with the HPA. The rebalancer is deliberately one replica with the
  `Recreate` strategy, so two copies can never trade the same strategy at
  once.
- **Secrets never live in git or Terraform state.** RDS manages its own
  master password in Secrets Manager. App secrets go in a Secrets Manager
  secret (or a Kubernetes Secret created from an env file), populated out of
  band.
- **Long-lived connections.** The ALB idle timeout is raised to 300 s so
  streamed chat answers aren't cut off.

## Cost notes

The staging defaults are a single NAT gateway, t3/t4g instance sizes, and no
MSK. EKS plus RDS plus ElastiCache plus NAT costs roughly a few hundred
dollars a month. Until there are real users, the local Docker stack or a
single small VM running `docker compose` is far cheaper.

## Future improvements

- CI pipeline: run `make test`, build images, push to ECR, `kubectl apply`.
- Separate migration job (Alembic) instead of `create_all` at startup.
- Observability: OpenTelemetry traces, metrics for order rejections and kill-switch trips.
