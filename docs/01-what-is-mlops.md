# 1. What is MLOps? (Start here)

This page assumes **zero** prior knowledge. By the end you'll understand what
every tool in this project is for and why it's there.

## The problem MLOps solves

Imagine a data scientist trains a great model in a Jupyter notebook. It predicts
customer churn with 85% accuracy. Everyone's excited. Then reality hits:

- "Can the website call it?" → a notebook isn't a service.
- "Which settings produced this exact model?" → nobody wrote it down.
- "It worked on your laptop but crashes on the server." → different library versions.
- "A teammate changed the code and accuracy secretly dropped." → no tests caught it.
- "It was great in January but it's useless now." → the world changed; the model didn't.

**MLOps** is the collection of practices and tools that fix all of these. It
borrows the discipline of **DevOps** (how normal software is reliably shipped
and run) and adds the two things that make ML special: **data** and a **model
that can silently degrade**.

## Traditional software vs. ML systems

```
Traditional:   code  ─────────────► build ─► test ─► deploy ─► monitor
ML (MLOps):    code + data + model ─► train ─► track ─► test ─► package ─► deploy ─► monitor ─► (retrain)
                       ▲                                                        │
                       └──────────── the loop: drift triggers retraining ◄──────┘
```

The extra challenges:

1. **Reproducibility.** The model depends on data + code + randomness + library
   versions. Change any one and you may get a different model. You must be able
   to recreate a model exactly.
2. **Experiment tracking.** You train dozens of models with different settings.
   You need a record of what you tried and how well each did.
3. **Data & model versioning.** "Version 3 of the model" must mean something
   precise, tied to the data and code that made it.
4. **Monitoring beyond uptime.** A normal service is "healthy" if it responds.
   An ML service can respond perfectly while giving increasingly *wrong*
   answers because the input data drifted away from what it learned on.

## The MLOps lifecycle, and the tool for each stage

Here's the full loop, mapped to the tools in this project:

| Stage | Question it answers | Tool here |
|---|---|---|
| **1. Data** | What are we learning from? | `data.py` (would be a DB/warehouse/DVC in real life) |
| **2. Feature engineering** | How do we turn raw data into model input? | `features.py` (scikit-learn pipeline) |
| **3. Training** | How do we fit the model? | `train.py` (scikit-learn) |
| **4. Experiment tracking** | What did we try, and how good was it? | **MLflow** |
| **5. Evaluation / quality gate** | Is it good enough to ship? | `evaluate.py` + **pytest** |
| **6. Packaging** | How do we make it run identically everywhere? | **Docker** |
| **7. Serving** | How do others use it? | **FastAPI** |
| **8. CI/CD** | How do we ship changes safely & automatically? | **GitHub Actions** |
| **9. Monitoring** | Is it healthy *and still accurate* in production? | **Prometheus + Grafana + Evidently** |
| **↺ Retraining** | When the world changes, refresh the model | triggered by monitoring |

Everything in this repo is one concrete example of this loop. There is no magic
— each tool does one of the jobs above.

## Three ideas worth really understanding

These three show up again and again. If you get these, you get MLOps.

### A. Reproducibility
> The same code + same data + same seed must always produce the same model.

We enforce it with a fixed `random_state` (see `config.py`), pinned dependency
versions (`requirements.txt`), and containers (`Dockerfile`). Without this you
can never debug a model or trust a result.

### B. Training/serving skew
> The data transformations at prediction time must be **identical** to those at
> training time.

The classic bug: training scales a column using the training set's average, but
the live service forgets to, or uses a different average. The model then sees
numbers in a range it never learned, and quietly returns nonsense — no error,
just wrong answers. We prevent it by putting all preprocessing *inside* the
saved model pipeline (see `features.py` / `model.py`), so serving literally
cannot do anything different from training.

### C. Data drift
> Models assume the future looks like the past. When it stops doing so, accuracy
> rots even though nothing crashes.

Example: a model learned on data where the average customer is 50. A campaign
brings in lots of 25-year-olds. The inputs now look different from training
data ("drift"), and predictions get worse. You can't see this in a latency
graph — you have to compare data distributions. That's what **Evidently** does
(see `monitoring/drift_report.py`).

## Next

→ Do the **Quick start** in the [README](../README.md), then read the
[hands-on walkthrough](03-walkthrough.md), which goes through the whole pipeline
file by file.
