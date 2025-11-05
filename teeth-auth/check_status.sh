#!/bin/bash

# Teeth Authentication System - Status Check

echo "🦷 Teeth Authentication System - Status Check"
echo "=============================================="
echo ""

cd "$(dirname "$0")"

# Check Python environment
echo "📦 Checking Python environment..."
if [ -d ".venv" ]; then
    echo "  ✓ Virtual environment exists"
    PYTHON_VERSION=$(.venv/bin/python3 --version 2>&1)
    echo "  ✓ Python: $PYTHON_VERSION"
else
    echo "  ❌ Virtual environment not found"
    exit 1
fi

# Check dependencies
echo ""
echo "📦 Checking dependencies..."
.venv/bin/python3 -c "import torch; print(f'  ✓ PyTorch {torch.__version__}')" 2>/dev/null || echo "  ❌ PyTorch not installed"
.venv/bin/python3 -c "import torchvision; print(f'  ✓ torchvision {torchvision.__version__}')" 2>/dev/null || echo "  ❌ torchvision not installed"
.venv/bin/python3 -c "import cv2; print(f'  ✓ OpenCV {cv2.__version__}')" 2>/dev/null || echo "  ❌ OpenCV not installed"
.venv/bin/python3 -c "import fastapi; print(f'  ✓ FastAPI')" 2>/dev/null || echo "  ❌ FastAPI not installed"

# Check model
echo ""
echo "🤖 Checking trained model..."
if [ -f "server/checkpoints/teeth_best.pth" ]; then
    MODEL_SIZE=$(du -h server/checkpoints/teeth_best.pth | cut -f1)
    echo "  ✓ Model checkpoint found ($MODEL_SIZE)"
else
    echo "  ❌ Model checkpoint not found"
    echo "     Run: python training/teeth_verification.py --root ../Teeth_Dataset --train"
fi

# Check templates
echo ""
echo "👥 Checking enrollment templates..."
if [ -f "server/templates.json" ]; then
    NUM_TEMPLATES=$(grep -o '"subject"' server/templates.json 2>/dev/null | wc -l)
    TEMPLATE_SIZE=$(du -h server/templates.json | cut -f1)
    echo "  ✓ Templates found ($NUM_TEMPLATES subjects, $TEMPLATE_SIZE)"
else
    echo "  ❌ Templates not found"
    echo "     Run: python training/teeth_verification.py --root ../Teeth_Dataset --enroll"
fi

# Check server status
echo ""
echo "🌐 Checking server..."
if curl -s http://localhost:8000/health > /dev/null 2>&1; then
    echo "  ✓ Server is running on http://localhost:8000"
    HEALTH=$(curl -s http://localhost:8000/health)
    echo "  ✓ Health: $HEALTH"
else
    echo "  ⚠️  Server is not running"
    echo "     Run: ./start_server.sh"
fi

# Check mobile app
echo ""
echo "📱 Checking mobile app..."
if [ -d "app/node_modules" ]; then
    echo "  ✓ App dependencies installed"
else
    echo "  ❌ App dependencies not installed"
    echo "     Run: cd app && npm install"
fi

# Network info
echo ""
echo "🌐 Network Information..."
IP_ADDRESS=$(ifconfig | grep "inet " | grep -v 127.0.0.1 | awk '{print $2}' | head -1)
echo "  Local IP: $IP_ADDRESS"
echo "  Server URL for physical device: http://$IP_ADDRESS:8000"

echo ""
echo "=============================================="
echo "Status check complete!"
