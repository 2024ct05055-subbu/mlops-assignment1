# Use offical lightweight python-slim image
FROM python:3.10-slim

# Prevent Python from writing .pyc files and buffer outputs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set work directory
WORKDIR /app

# Install system dependencies needed for compiling some packages if any
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first for leveraging Docker layer caching
COPY requirements.txt .

# Install python dependencies securely
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code, API application, and models
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/

# Create a non-root system user and switch permissions for security
RUN useradd -u 8888 appuser && chown -R appuser:appuser /app
USER appuser

# Expose service port
EXPOSE 8000

# Run the FastAPI app using Uvicorn
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
