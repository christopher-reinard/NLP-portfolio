FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project --no-hashes -o requirements.txt \
    && grep -vE '^(nvidia-|triton)' requirements.txt > requirements-cpu.txt \
    && uv pip install --system --no-cache --torch-backend cpu -r requirements-cpu.txt
COPY main.py ./
COPY src ./src
ENV HF_HOME=/app/.cache/huggingface
RUN mkdir -p models .cache/huggingface && chmod -R 777 models .cache
EXPOSE 8000
CMD ["sh", "-c", "python -m src.safety_guardrails.ops.download_models && exec fastapi run main.py --host 0.0.0.0 --port 8000"]
