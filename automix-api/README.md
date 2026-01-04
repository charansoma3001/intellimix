# Automix API

A FastAPI-based service for automatically mixing audio tracks using MixingBear.

## Quick Start

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install system dependencies (macOS)
brew install ffmpeg redis

# Copy environment file
cp .env.example .env

# Run the API
uvicorn app.main:app --reload
```

## Project Structure

```
automix-api/
├── app/
│   ├── main.py              # FastAPI app entry
│   ├── api/                 # API routes
│   ├── core/                # Core mixing engine
│   ├── tasks/               # Celery background tasks
│   ├── models/              # Pydantic schemas
│   └── storage/             # Database & S3 handlers
├── docker/                  # Docker configuration
├── tests/                   # Tests
└── requirements.txt
```

## API Documentation

Once running, visit `http://localhost:8000/docs` for interactive API documentation.
