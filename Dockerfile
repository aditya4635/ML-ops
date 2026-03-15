FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p data models

# Expose ports for API and Dashboard
EXPOSE 8000 8050

# Train model and start services
CMD ["sh", "-c", "python -m ml.train && uvicorn api.main:app --host 0.0.0.0 --port 8000 & python dashboard/app.py & wait"]
