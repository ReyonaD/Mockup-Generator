#!/bin/bash

# AI Mockup Generator - Backend Startup Script

cd "$(dirname "$0")/backend"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install/upgrade dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Run the server
echo ""
echo "=========================================="
echo "  AI Mockup Generator Backend"
echo "  Server: http://localhost:8080"
echo "  API Docs: http://localhost:8080/docs"
echo "=========================================="
echo ""

python -m uvicorn main:app --reload --host 0.0.0.0 --port 8080
