#!/bin/bash

# Start the Teeth Authentication Server

echo "🦷 Starting Teeth Authentication Server..."
echo "========================================"

cd "$(dirname "$0")"

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found. Please run setup first."
    exit 1
fi

# Check if model exists
if [ ! -f "server/checkpoints/teeth_best.pth" ]; then
    echo "❌ Model checkpoint not found. Please train the model first."
    exit 1
fi

# Check if templates exist
if [ ! -f "server/templates.json" ]; then
    echo "❌ Templates not found. Please run enrollment first."
    exit 1
fi

# Start the server
echo "✓ Starting server on http://0.0.0.0:8000"
.venv/bin/python3 -m uvicorn server.app:app --host 0.0.0.0 --port 8000
