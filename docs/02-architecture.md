# 2. Architecture — how the pieces fit together

This page shows the system as a whole: what runs where, and how data flows
between the parts. Two views: the **training-time** flow and the
**production/serving** flow.

## Training time (offline)

This happens when you run `make train` (or when CI runs, or on a schedule).

```
   data.py                 model.py = features.py + classifier
 ┌──────────┐   X, y     ┌───────────────────────────────────┐
 │ generate │──────────► │ Pipeline:                          │
 │ / load   │            │   preprocess → gradient boosting   │
 │ dataset  │            └───────────────────────────────────┘
 └──────────┘                      │ fit()
      │                            ▼
      │ split            evaluate.py computes metrics on the TEST set
      │ (train/test)              │
      ▼                           ▼
                          ┌───────────────┐        ┌──────────────────┐
                          │    MLflow     │        │  models/*.joblib │
                          │ logs params,  │        │  (for the API    │
                          │ metrics,model │        │   to load)       │
                          └───────────────┘        └──────────────────┘
```

Key point: training produces **two** outputs — a *record* in MLflow (for humans
to compare runs) and a *saved model file* (for the service to serve). Both come
from the exact same pipeline object, so there's no skew.

## Production time (online / serving)

This is the running stack from `docker compose up`.

```
                 HTTP POST /predict
   client  ──────────────────────────►  ┌───────────────────────────┐
 (website,                               │  FastAPI app (api/main.py) │
  script,                                │  1. Pydantic validates in  │
  curl)   ◄──────────────────────────    │  2. model.predict_proba    │
            {churn_probability: 0.82}     │  3. records metrics        │
                                          └───────────┬───────────────┘
                                                      │ loaded once at startup
                                                      ▼
                                              models/model.joblib
                                                      │
                 /metrics (Prometheus text)           │
   ┌───────────────┐   scrape    ┌─────────────┐      │
   │  Prometheus   │◄────────────│  the API    │──────┘
   │ (time-series) │   every 5s  │  exposes    │
   └──────┬────────┘             │  counters   │
          │ query                └─────────────┘
          ▼
   ┌───────────────┐
   │   Grafana     │   ← you watch dashboards here
   │  dashboards   │
   └───────────────┘

   Separately / periodically:
   ┌──────────────────────────────────────────────┐
   │ Evidently (monitoring/drift_report.py)         │
   │ compares recent production data vs. training   │
   │ data → HTML report flagging drifted features   │
   └──────────────────────────────────────────────┘
```

## What each container is (docker-compose)

| Container | Image | Port | Role |
|---|---|---|---|
| `api` | built from our `Dockerfile` | 8000 | trains on startup, then serves predictions + `/metrics` |
| `mlflow` | built from our `Dockerfile` | 5000 | serves the experiment-tracking UI over the shared `mlruns` volume |
| `prometheus` | `prom/prometheus` | 9090 | scrapes & stores the API's metrics |
| `grafana` | `grafana/grafana` | 3000 | charts the metrics from Prometheus |

They share a private Docker network and address each other by service name
(e.g. Prometheus scrapes `api:8000`). The `api` and `mlflow` containers share a
named volume `mlruns`, so a model trained by `api` shows up in the `mlflow` UI.

## Two kinds of monitoring (don't confuse them!)

1. **Operational monitoring** (Prometheus + Grafana): *Is the service fast and
   up?* Counts requests, measures latency, tracks error rates. Same as any web
   service.
2. **ML monitoring** (Evidently): *Is the model still right?* Watches whether
   the input data (and, when you have labels, the accuracy) is drifting away
   from training conditions. This is the part unique to ML.

A production ML system needs **both**. A fast service giving wrong answers is
still a broken service.

## Where this would grow in a real company

This project is deliberately laptop-sized. The same shapes scale up like so:

- `data.py` → a data warehouse (e.g. BigQuery/Postgres) + **DVC** or a feature store for versioning.
- `joblib` file → the **MLflow Model Registry** with staging/production stages.
- `docker compose` → **Kubernetes** (e.g. with KServe/Seldon) for scaling & rollout.
- CI builds the image → **CD** pushes it to a registry and deploys automatically.
- Drift report run by hand → a scheduled job that alerts and can trigger retraining.

Crucially, **none of the Python code would change** — only where things run.
That's the payoff of the structure.
