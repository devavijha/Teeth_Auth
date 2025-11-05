# 🦷 Teeth Authentication System - Quick Reference

## ✅ System Status
All components are installed and configured:
- ✅ Python 3.9.6 with PyTorch 2.8.0
- ✅ Model trained (99.86% AUC, 1.05% EER)
- ✅ 130 subjects enrolled
- ✅ Server running on port 8000
- ✅ Mobile app ready to launch

## 🚀 Quick Start Commands

### Check System Status
```bash
./check_status.sh
```

### Server Management
```bash
# Start server (if not running)
./start_server.sh

# Check server health
curl http://localhost:8000/health

# Stop server
kill $(lsof -ti:8000)

# View logs
tail -f server.log
```

### Launch Mobile App
```bash
cd app
npx expo start

# Then:
# - Press 'i' for iOS simulator
# - Press 'a' for Android emulator
# - Scan QR with Expo Go for physical device
```

## 🌐 Network Configuration

### Current Setup
- **Server**: http://localhost:8000
- **Local IP**: 10.215.221.181
- **Physical Device URL**: http://10.215.221.181:8000

### API Endpoints
- `GET /health` - Server health check
- `POST /verify_one` - 1:1 verification (requires image + subject_id)
- `POST /identify_top1` - 1:N identification (requires image)
- `POST /enroll` - Enroll new subject

## 📊 Model Performance
- **Architecture**: ResNet-18 + ArcFace
- **Training AUC**: 0.9986 (99.86%)
- **Training EER**: 1.05%
- **Embedding Size**: 512 dimensions
- **EER Threshold**: 0.3819

## 🔧 Common Tasks

### Retrain Model
```bash
.venv/bin/python3 training/teeth_verification.py \
  --root ../Teeth_Dataset \
  --train \
  --epochs 30 \
  --batch_size 32 \
  --lr 0.0003
```

### Re-generate Templates
```bash
.venv/bin/python3 training/teeth_verification.py \
  --root ../Teeth_Dataset \
  --enroll \
  --split Training \
  --out server/templates.json
```

### Evaluate Model
```bash
.venv/bin/python3 training/teeth_verification.py \
  --root ../Teeth_Dataset \
  --evaluate \
  --split Testing
```

### Export to ONNX
```bash
.venv/bin/python3 training/export_onnx.py
```

## 📱 Mobile App Usage

1. **Launch App**: `cd app && npx expo start`
2. **Grant Permissions**: Allow camera access when prompted
3. **Capture**: Position teeth in the white rectangle overlay
4. **Move Slightly**: Between captures for liveness check
5. **Verify (1:1)**: Enter subject ID and verify
6. **Identify (1:N)**: Search all enrolled subjects

## 🐛 Troubleshooting

### Server won't start
```bash
# Check if port 8000 is in use
lsof -ti:8000

# Kill existing process
kill $(lsof -ti:8000)

# Restart server
./start_server.sh
```

### Mobile app can't connect
- iOS Simulator: Use `localhost:8000`
- Android Emulator: Use `10.0.2.2:8000`
- Physical Device: Use `10.215.221.181:8000`
- Check firewall settings
- Ensure devices on same network

### Model checkpoint not found
```bash
# Check if model exists
ls -lh server/checkpoints/teeth_best.pth

# If missing, retrain
.venv/bin/python3 training/teeth_verification.py --root ../Teeth_Dataset --train
```

## 📁 Project Structure
```
teeth-auth/
├── training/              # Training scripts
│   ├── teeth_verification.py   # Main training/eval/enroll
│   ├── data_tools.py           # Dataset utilities
│   └── export_onnx.py          # ONNX export
├── server/                # FastAPI backend
│   ├── app.py            # Server application
│   ├── checkpoints/      # Model weights (44MB)
│   └── templates.json    # Enrolled subjects (1.8MB)
├── app/                   # React Native mobile app
│   ├── App.tsx           # Main app component
│   ├── components/       # UI components
│   └── lib/              # API & utilities
├── .venv/                # Python virtual environment
├── start_server.sh       # Server startup script
├── check_status.sh       # System status check
└── README.md             # Full documentation
```

## 📞 Support

For issues or questions, refer to:
- Full documentation: `README.md`
- Training logs: Check console output
- Server logs: `server.log`
- System status: `./check_status.sh`
