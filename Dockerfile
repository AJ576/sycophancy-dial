FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src/ ./src/
COPY configs/ ./configs/
COPY artifacts/ ./artifacts/
COPY reports/ ./reports/
COPY app.py README.md ./

RUN pip install --no-deps -e .

EXPOSE 7860 8000

# Default to the Gradio studio; override CMD for FastAPI:
#   docker run -p 8000:8000 <image> uvicorn sycophancy_dial.api:app --host 0.0.0.0 --port 8000
CMD ["python", "app.py"]
