FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS builder
WORKDIR /app
COPY requirements-service.txt .
# model_utils imports torch + transformers (tokenizer), so the image needs them too (CPU build).
# Every version in requirements-service.txt matches uv.lock (checked by a test).
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
 -r requirements-service.txt

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
WORKDIR /app
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin/uvicorn /usr/local/bin/uvicorn

# Runtime code and one small config file only: no data, no keys.
COPY src/ src/
COPY results/distilbert_temperature_scaling.json results/distilbert_temperature_scaling.json

# Models are mounted read-only at /app/models at runtime, not baked into the image.
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "hotel_router.service:app", "--host", "0.0.0.0", "--port", "8000"]
