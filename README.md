# Churn MLOps — Learn MLOps by Building One Real System

Welcome! This is a complete, working **MLOps** project built entirely with
open-source tools. It is designed for someone **new to AI/ML** who wants to
understand how machine-learning systems are actually run in production — not
just how to train a model in a notebook.

You will build, run, and operate a service that **predicts which customers are
about to leave ("churn")** — and, more importantly, you'll see every supporting
piece that makes it production-grade: experiment tracking, testing, packaging,
APIs, containers, CI/CD, and monitoring.

> **New to the terms?** Start with [`docs/01-what-is-mlops.md`](docs/01-what-is-mlops.md).
> It explains, in plain language, what MLOps is and why each tool here exists.
> There's also a [glossary](docs/glossary.md) of every term used.

---

## What is MLOps, in one sentence?

> **MLOps** = the practices and tools for taking a machine-learning model from
> an experiment on your laptop to a reliable, monitored service that other
> people and systems can depend on — and keeping it healthy over time.

Regular software goes: **write code → test → deploy → monitor**.
ML adds **data** and a **model** to the mix, so MLOps also needs:
**track experiments → version data & models → detect when the model goes stale**.

---

## The tech stack (all open source)

| Concern | Tool | What it does here |
|---|---|---|
| Model | **scikit-learn** | Gradient-boosted trees that learn churn from tabular data |
| Experiment tracking | **MLflow** | Records every training run: settings, scores, and the model |
| Serving (API) | **FastAPI + Uvicorn** | Exposes the model as a web service with `/predict` |
| Input validation | **Pydantic** | Rejects malformed requests before they reach the model |
| Testing | **pytest** | Unit tests + a "model must beat random" quality gate |
| Packaging | **Docker + Compose** | Reproducible containers for every service |
| CI/CD | **GitHub Actions** | Lints, tests, and builds automatically on every push |
| Metrics | **Prometheus + Grafana** | Live dashboards of traffic, latency, predictions |
| Drift detection | **Evidently** | Flags when production data stops looking like training data |
| Code quality | **ruff + pre-commit** | Consistent style, caught automatically |

> **About the model:** we train our *own* model with scikit-learn (fully open
> source, runs on any CPU in seconds, no downloads). Because *you* train it,
> the experiment-tracking and monitoring parts actually make sense. The last
> section of [`docs/03-walkthrough.md`](docs/03-walkthrough.md) shows how to
> swap in a pretrained open-source model from Hugging Face instead.

---

## Quick start (5 minutes)

You need **Python 3.11, 3.12, or 3.13**. (Very new releases like 3.14 don't yet
have prebuilt packages for numpy/scikit-learn — `make venv` auto-selects a
compatible interpreter if you have one. If you only have 3.14, use the **Docker
path** below instead; it ships its own Python and works regardless.)

```bash
# 1. Set up an isolated environment and install everything
make venv
make install

# 2. Train the model (creates data, trains, logs the run to MLflow)
make train

# 3. Serve it as an API
make serve
```

Now open **http://localhost:8000/docs** — an interactive page where you can
click "Try it out" on `/predict`, fill in a customer, and get a live churn
prediction. 🎉

Or call it from another terminal:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure_months":2,"monthly_charges":99.9,"total_charges":199.8,
       "num_support_tickets":5,"age":70,"contract_type":"month_to_month",
       "payment_method":"electronic_check","has_internet":"yes","is_senior":"yes"}'
```

### See your experiments

```bash
make mlflow-ui    # then open http://localhost:5000
```

### Run the full production stack (needs Docker)

```bash
make docker-up    # API + MLflow + Prometheus + Grafana, all wired together
```

| Service | URL | Login |
|---|---|---|
| Prediction API | http://localhost:8000/docs | — |
| MLflow (experiments) | http://localhost:5000 | — |
| Prometheus (raw metrics) | http://localhost:9090 | — |
| Grafana (dashboards) | http://localhost:3000 | admin / admin |

In Grafana, open the pre-loaded **"Churn API Monitoring"** dashboard, then fire
a few predictions and watch the charts move.

---

## Every `make` command

```
make help        # list all commands
make venv        # create the .venv virtual environment
make install     # install dependencies
make train       # train + log the model
make serve       # run the API locally
make test        # run the test suite
make lint        # check code style/bugs
make format      # auto-format the code
make drift       # generate the Evidently data-drift report
make mlflow-ui   # open the experiment-tracking UI
make docker-up   # start the whole stack with Docker
make docker-down # stop the stack
make clean       # delete generated files
```

---

## How the project is laid out

```
mlops/
├── README.md                 ← you are here
├── docs/                     ← the learning material (read these!)
│   ├── 01-what-is-mlops.md
│   ├── 02-architecture.md
│   ├── 03-walkthrough.md
│   └── glossary.md
├── src/churn/                ← the Python package
│   ├── config.py             ← all settings in one place
│   ├── data.py               ← dataset + schema
│   ├── features.py           ← preprocessing (prevents training/serving skew)
│   ├── model.py              ← the model definition
│   ├── train.py              ← trains + logs to MLflow   (make train)
│   ├── evaluate.py           ← the metrics
│   └── api/                  ← the FastAPI service       (make serve)
│       ├── main.py
│       └── schemas.py
├── tests/                    ← pytest suite              (make test)
├── monitoring/               ← Prometheus, Grafana, Evidently
├── Dockerfile                ← builds the API image
├── docker-compose.yml        ← runs the whole stack
├── requirements*.txt         ← pinned dependencies
└── .github/workflows/ci.yml  ← the CI pipeline
```

**Every source file starts with a `WHY THIS FILE EXISTS` comment** explaining
the MLOps concept it demonstrates. Reading the code top-to-bottom is itself a
mini-course.

---

## Suggested learning path

1. Read [`docs/01-what-is-mlops.md`](docs/01-what-is-mlops.md) — the concepts.
2. Do the **Quick start** above and make a prediction.
3. Read [`docs/03-walkthrough.md`](docs/03-walkthrough.md) — it walks the whole
   pipeline file by file, in order, and gives you exercises.
4. Read [`docs/02-architecture.md`](docs/02-architecture.md) — how the pieces
   fit together as a system.
5. Keep [`docs/glossary.md`](docs/glossary.md) open for any unfamiliar word.

Have fun — and don't be afraid to break things. That's what the tests and
reproducible setup are for.
