# 3. Hands-on walkthrough

Follow this in order. It takes you through the whole pipeline, file by file,
with things to **try** and **break** along the way. Make sure you've run
`make venv && make install` first.

---

## Step 1 — Look at the data

The model learns from a table of customers. Generate and peek at it:

```bash
make train          # this creates data/churn.csv the first time
head -3 data/churn.csv
```

Each row is a customer; the `churned` column (0 or 1) is what we predict.
Open [`src/churn/data.py`](../src/churn/data.py). Notice:

- The **schema** (`NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `TARGET`) is
  defined once and imported everywhere. One source of truth = no column-name bugs.
- The data is generated from a **fixed seed**, so it's identical every time
  (reproducibility).

> 🧪 **Try:** set `CHURN_N_SAMPLES=20000` in a `.env` file, delete
> `data/churn.csv`, and run `make train` again. More data usually → better model.

---

## Step 2 — Understand preprocessing (the skew trap)

Open [`src/churn/features.py`](../src/churn/features.py). This builds a
scikit-learn `ColumnTransformer` that:

- fills missing values, scales numbers, and one-hot-encodes categories.

The crucial idea: this preprocessing is **part of the model pipeline**
(see [`model.py`](../src/churn/model.py)). When we save the model, the
preprocessing is saved with it. So the API cannot accidentally transform data
differently from training — the #1 cause of silently-wrong ML services. This is
**training/serving skew**, and the pipeline design makes it structurally
impossible here.

---

## Step 3 — Train and track

Run training and read the output:

```bash
make train
```

You'll see metrics printed (accuracy, precision, recall, f1, roc_auc). Open
[`src/churn/train.py`](../src/churn/train.py) and notice the three jobs:
**train**, **evaluate on held-out test data**, and **log everything to MLflow**.

Now view the experiment record:

```bash
make mlflow-ui      # open http://localhost:5000
```

Click your run. You'll see the **parameters** used and the **metrics** achieved,
plus the saved model. This is the difference between MLOps and a notebook:
*every* run is recorded and comparable.

> 🧪 **Try:** run training a few times with different settings and compare them
> in MLflow:
> ```bash
> CHURN_MAX_DEPTH=3 make train
> CHURN_MAX_DEPTH=12 CHURN_LEARNING_RATE=0.1 make train
> ```
> Which settings gave the best `roc_auc`? That's experiment tracking at work.

---

## Step 4 — Serve the model

```bash
make serve
```

Open **http://localhost:8000/docs**. This interactive page is generated
automatically by FastAPI from the Pydantic schemas in
[`src/churn/api/schemas.py`](../src/churn/api/schemas.py).

Click **POST /predict → Try it out**, edit the example customer, and **Execute**.
You get back a churn probability from the model you just trained.

> 🧪 **Try the validation:** change `contract_type` to `"lifetime"` (not a real
> option) and Execute. You get a clear **422** error *before* the model runs —
> Pydantic refused bad input. That's how you stop garbage-in/garbage-out.

Open [`src/churn/api/main.py`](../src/churn/api/main.py) and note:
- the model is loaded **once at startup** (`lifespan`), not per request;
- `/health` tells an orchestrator whether the service is ready;
- every prediction updates **Prometheus metrics**.

---

## Step 5 — Test like production

```bash
make test
```

Open the [`tests/`](../tests) folder. Beyond ordinary unit tests, note
`test_model.py::test_model_beats_random` — a **quality gate** asserting the
model's ROC-AUC is well above chance. If a code change breaks training, this
test goes red and CI blocks the change. ML tests check *behaviour and quality*,
not just "does it run".

> 🧪 **Try:** open `src/churn/model.py` and set `max_iter=1` (a deliberately
> crippled model), then run `make test`. Watch the quality gate fail. Undo it.

---

## Step 6 — Monitor in production

Bring up the whole stack (needs Docker):

```bash
make docker-up
```

Then generate some traffic (in another terminal):

```bash
for i in $(seq 1 50); do
  curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
    -d '{"tenure_months":'"$((RANDOM % 70))"',"monthly_charges":80,"total_charges":900,
         "num_support_tickets":'"$((RANDOM % 6))"',"age":'"$((20 + RANDOM % 60))"',
         "contract_type":"month_to_month","payment_method":"electronic_check",
         "has_internet":"yes","is_senior":"no"}' > /dev/null
done
```

Open **Grafana** at http://localhost:3000 (admin / admin) → dashboard
**"Churn API Monitoring"**. Watch predictions/second, the churn-vs-stay mix, and
latency update live. That's **operational monitoring**.

---

## Step 7 — Detect data drift (ML monitoring)

```bash
make drift          # installs Evidently, then builds the report
```

Open `monitoring/drift_report.html` in a browser. The script
([`monitoring/drift_report.py`](../monitoring/drift_report.py)) compares the
training distribution against *simulated* recent production data where bills
rose and customers got younger. Evidently flags exactly which columns drifted.

In real life a growing drift score is your signal to **retrain** — closing the
MLOps loop.

---

## Step 8 (optional) — Use a pretrained open-source model

You asked about open-source *models*. The one we train is itself open, but you
can also serve a pretrained open model from **Hugging Face** (also open source).
Here's the smallest possible example of a sentiment classifier using the
open-source `distilbert` model. It shows that the *serving pattern is identical*
— only what's inside `predict` changes.

```bash
pip install "transformers~=4.44" "torch~=2.4"
```

```python
# save as hf_demo.py, then: uvicorn hf_demo:app --port 8001
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

# Downloads a small, open-source model from Hugging Face on first run.
clf = pipeline("sentiment-analysis",
               model="distilbert-base-uncased-finetuned-sst-2-english")

app = FastAPI(title="Sentiment API")

class In(BaseModel):
    text: str

@app.post("/predict")
def predict(body: In):
    result = clf(body.text)[0]
    return {"label": result["label"], "score": round(result["score"], 4)}
```

Everything you learned — validation, `/health`, metrics, Docker, CI, drift —
applies unchanged. The churn model is the better teaching example because *you*
train it (so MLflow and monitoring have something real to show), but this proves
the pattern generalises to large pretrained models too.

---

## Where to go next

- Add a second model type in `model.py` and compare it in MLflow.
- Promote your best model using the **MLflow Model Registry**.
- Add an alert in Grafana (e.g. latency p95 > 200ms).
- Schedule `drift_report.py` to run nightly.
- Deploy the container to a cloud service or a Kubernetes cluster.

You now have a mental model of a real MLOps system — and a working one to
experiment with.
