# Use Python 3.11 slim image as base
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Set environment variables early for better caching
ENV PYTHONUNBUFFERED=1 \
    FLASK_APP=backend/app.py \
    FLASK_ENV=production \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies for OpenCV and audio processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    portaudio19-dev \
    python3-dev \
    libjpeg-dev \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file FIRST for better caching
COPY backend/requirements.txt .

# Install Python dependencies with retry logic and timeout
RUN pip install --default-timeout=1000 --retries 5 --prefer-binary -r requirements.txt

# Remove build dependencies to reduce image size
RUN apt-get update && apt-get remove -y build-essential python3-dev && \
    apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

# Copy backend code
COPY backend/ /app/backend/

# Copy .env file if exists (optional)
COPY backend/.env* /app/backend/

# Expose port 5000 for Flask backend
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=50s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:5000/api/health')" || exit 1

# Run the Flask application
CMD ["python", "backend/app.py"]
