# Stage 1: install the libraries. pip and its cache stay behind in this stage.
FROM python:3.12-slim AS build
WORKDIR /build
RUN python -m venv /opt/venv
COPY docker/requirements.txt .
RUN /opt/venv/bin/pip install --no-cache-dir --require-hashes -r requirements.txt \
    && /opt/venv/bin/pip uninstall --yes pip

# Stage 2: only what runs.
FROM python:3.12-slim
# The API may only write its prediction log, to the volume mounted at /predictions.
RUN useradd --create-home --uid 10001 app && install -d -o app -g app /predictions
COPY --from=build /opt/venv /opt/venv
COPY src/acv/__init__.py src/acv/api.py src/acv/decision.py src/acv/evaluate.py \
    src/acv/prediction_log.py src/acv/predictor.py src/acv/text.py /app/acv/
# The folder written by `python -m acv.export`. The model is part of the image, so one image
# tag always means one model.
ARG MODEL_DIR=models/serving
COPY ${MODEL_DIR} /app/model

ARG IMAGE_VERSION=dev
ARG MODEL_VERSION=unknown
LABEL org.opencontainers.image.title="arabic-customer-voice" \
    org.opencontainers.image.version="${IMAGE_VERSION}" \
    acv.model.version="${MODEL_VERSION}"
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ACV_MODEL_DIR=/app/model \
    ACV_MAX_BATCH=64 \
    ACV_THREADS=0
WORKDIR /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/ready', timeout=2)"]
CMD ["uvicorn", "--factory", "acv.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
