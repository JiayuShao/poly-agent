FROM python:3.12-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[postgres]"

# Copy source code
COPY . .

# Create data directory
RUN mkdir -p /app/data

CMD ["python", "-m", "src.main"]
