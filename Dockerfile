# Dockerfile — a recipe for a reproducible container image of our API.
#
# WHY DOCKER?  A container bundles the exact OS libraries, Python version, and
# dependencies with your code, so the thing that runs in production is byte-for-
# byte the thing you tested. It is the standard unit of deployment in MLOps.

# Pin a specific, slim Python base. (Not "latest" — that would drift over time.)
FROM python:3.11-slim

# Settings that make Python behave well inside containers.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies FIRST and as their own layer. Docker caches layers, so
# as long as requirements.txt doesn't change, rebuilds skip reinstalling.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Now copy the source and install our package.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e . --no-deps

# Bake a trained model into the image so `docker run churn-api` works on its
# own. (docker-compose overrides this to retrain into a shared volume.)
RUN python -m churn.train

# Run as a non-root user — a basic but important security practice.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Let Docker/Kubernetes know when the service is truly ready.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "churn.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
