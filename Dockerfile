FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first for better layer caching.
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

EXPOSE 8000

# The container reads ANTHROPIC_API_KEY (and optionally FINNHUB_API_KEY) from
# the environment at run time:
#   docker run -e ANTHROPIC_API_KEY=... -p 8000:8000 tradingagents
CMD ["uvicorn", "webapp.server:app", "--host", "0.0.0.0", "--port", "8000"]
