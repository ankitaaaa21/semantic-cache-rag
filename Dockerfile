FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# CPU-only PyTorch keeps the image small (no CUDA wheels).
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt

COPY rag_platform ./rag_platform
COPY data ./data
COPY pyproject.toml README.md ./

RUN useradd --create-home --uid 1000 app \
 && mkdir -p /app/local_data /app/reports /app/.cache \
 && chown -R app:app /app
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "rag_platform.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
