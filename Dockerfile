# ============================================================
#  Email Triage & Response Environment – Dockerfile
#  Base: python:3.10-slim
#  Target: Hugging Face Spaces (Docker SDK)
# ============================================================

FROM python:3.10-slim

# ---- metadata ----
LABEL maintainer="OpenEnv Hackathon"
LABEL description="Email Triage & Response RL Environment"
LABEL version="1.0.0"

# ---- system dependencies ----
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ---- working directory ----
WORKDIR /app

# ---- Python dependencies (cached layer) ----
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# ---- copy project files ----
COPY env/           /app/env/
COPY inference.py   /app/inference.py
COPY openenv.yaml   /app/openenv.yaml
COPY README.md      /app/README.md

# ---- environment variable defaults ----
ENV API_BASE_URL="https://api.openai.com/v1"
ENV MODEL_NAME="gpt-4.1-mini"
# HF_TOKEN must be supplied at runtime:
# docker run -e HF_TOKEN=<your_token> email-triage-env

# ---- non-root user for security ----
RUN useradd -m -u 1000 appuser
USER appuser

# ---- entry point ----
CMD ["python", "inference.py"]
