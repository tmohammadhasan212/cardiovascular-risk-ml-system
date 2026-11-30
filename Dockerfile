FROM python:3.12-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements-phase1.lock.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-phase1.lock.txt

# Copy only serving code and deployed research artifacts, never workspace history.
COPY app ./app
COPY src ./src
COPY models/deployed ./models/deployed
COPY scripts/history_backup.py ./scripts/history_backup.py

# Preload font cache and verify setup
RUN python -c "import sklearn, shap, fastapi, sqlalchemy; print('Container dependencies verified.')"

# Serve without root privileges; private history has its own writable directory.
RUN useradd --system --uid 10001 --create-home cardio && \
    mkdir -p /app/private /tmp/matplotlib && \
    chown cardio:cardio /app/private /tmp/matplotlib && chmod 700 /app/private /tmp/matplotlib
USER cardio

# Expose API port
EXPOSE 8000

# Healthcheck
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start Uvicorn application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
