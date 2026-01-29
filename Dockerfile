FROM python:3.10-slim

WORKDIR /app

# Install system dependencies if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY client/ ./client/
COPY server/ ./server/
COPY simulation/ ./simulation/

# Default command (can be overridden)
CMD ["python", "server/server_app.py"]
