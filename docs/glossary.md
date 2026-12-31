# Glossary

Plain-language definitions of every term used in this project. Skim it once,
then come back whenever a word is unclear.

### Core ML

- **Model** — a mathematical function learned from data that maps inputs
  (customer features) to an output (churn probability).
- **Feature** — one input column, e.g. `monthly_charges`. "Feature engineering"
  is the work of turning raw data into useful features.
- **Target / label** — the thing you're predicting. Here: `churned` (0/1).
- **Training** — the process of fitting a model to data (`model.fit(...)`).
- **Classifier** — a model that predicts a category (churn vs. stay).
- **Tabular data** — data in rows and columns (like a spreadsheet), as opposed
  to images, audio, or free text.
- **Hyperparameter** — a setting you choose *before* training (e.g. tree depth),
  as opposed to values the model learns by itself.
- **Train/test split** — holding back some data the model never sees during
  training, so you can measure honestly how it does on new data.
- **Overfitting** — when a model memorises the training data and performs well
  there but badly on new data.

### Metrics

- **Accuracy** — fraction of predictions that are correct. Can mislead when one
  class is rare.
- **Precision** — of the ones you flagged positive, how many really were.
- **Recall** — of the ones that really were positive, how many you caught.
- **F1** — the balance (harmonic mean) of precision and recall.
- **ROC-AUC** — how well the model *ranks* positives above negatives, from 0.5
  (random) to 1.0 (perfect). The usual headline metric for churn.

### MLOps concepts

- **MLOps** — practices/tools to reliably build, deploy, and operate ML systems
  over time (ML + DevOps).
- **Reproducibility** — being able to recreate an exact result from the same
  code, data, and seed.
- **Experiment tracking** — recording each training run's settings, metrics, and
  artifacts so runs are comparable. (Here: MLflow.)
- **Model registry** — a versioned catalogue of trained models with stages like
  "staging" and "production". (An MLflow feature.)
- **Artifact** — any file produced by a run: the saved model, metrics, plots.
- **Training/serving skew** — when preprocessing differs between training and
  serving, producing silently wrong predictions. The enemy.
- **Data drift** — when live input data's distribution moves away from the
  training data, degrading accuracy without any error.
- **Quality gate** — an automated check (a test) that blocks shipping a model
  that isn't good enough.
- **Pipeline** — (1) a scikit-learn object chaining preprocessing + model;
  (2) more loosely, the whole train→deploy→monitor flow. Context tells which.

### Engineering / Ops

- **API** — Application Programming Interface; here, the HTTP service other
  programs call to get predictions.
- **Endpoint** — a specific URL+method on an API, e.g. `POST /predict`.
- **FastAPI / Uvicorn** — the framework for writing the API / the server that
  runs it.
- **Pydantic** — library that validates and parses request data against a schema.
- **Schema** — the declared shape and rules for data (types, allowed values).
- **Container / Docker image** — a self-contained bundle of OS libs + code +
  deps that runs identically anywhere. An **image** is the built artifact; a
  **container** is a running instance of it.
- **docker-compose** — a tool to run several containers together as one stack.
- **Volume** — persistent storage that outlives a container; shared here between
  the API and MLflow.
- **CI/CD** — Continuous Integration / Continuous Delivery: automatically
  testing every change (CI) and shipping it (CD). (Here: GitHub Actions.)
- **Linter / formatter** — tools that flag likely bugs/style issues (lint) and
  rewrite code to a consistent style (format). (Here: ruff.)
- **pre-commit** — runs checks automatically before each git commit.
- **Health check / readiness probe** — an endpoint (`/health`) an orchestrator
  polls to know if the service is ready for traffic.

### Monitoring

- **Prometheus** — a time-series database that scrapes numeric metrics from
  services and stores them.
- **Scrape** — Prometheus periodically fetching the `/metrics` endpoint.
- **Grafana** — a dashboard tool that charts data from Prometheus.
- **Counter / Histogram / Gauge** — types of Prometheus metrics: a
  monotonically increasing count, a distribution of values (e.g. latencies), and
  a value that can go up or down.
- **Evidently** — an open-source library that detects data/target drift and
  renders reports.
- **Operational vs. ML monitoring** — "is it fast and up?" vs. "is it still
  accurate?". You need both.

### Open source

- **Open source** — software whose code is freely available to use, inspect, and
  modify. Every tool in this project is open source.
- **Hugging Face** — a hub of open-source pretrained models (e.g. `distilbert`).
- **scikit-learn** — the classic open-source Python library for tabular ML.
