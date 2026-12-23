FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    KAGS_MODEL_PATH=/app/models/gbm.joblib \
    KAGS_MODEL_PATH_MULE=/app/models/gbm_mule.joblib \
    KAGS_MODEL_PATH_PAIR=/app/models/gbm_pair.joblib
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

# Train demo models for all three domains on the synthetic benchmark at build time
# (override by mounting your own artifacts at the paths above).
RUN kags-drift train-all --clients 600 --seed 7 --out-dir /app/models

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["kags-drift", "serve", "--host", "0.0.0.0", "--port", "8000"]
