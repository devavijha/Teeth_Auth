# 🦷 Teeth-Based Biometric Authentication System

A complete end-to-end biometric authentication system using dental patterns for identity verification. This system uses deep learning (ResNet-18 + ArcFace) to extract unique features from teeth images and performs both 1:1 verification and 1:N identification.

## 📊 System Overview

- **Model**: ResNet-18 with ArcFace loss (512-D embeddings)
- **Performance**: 99.86% AUC, 1.05% EER
- **Backend**: FastAPI server for inference
- **Frontend**: React Native (Expo) mobile app
- **Enrolled Subjects**: 130 individuals
- **Preprocessing**: Grayscale → CLAHE → Resize 175×175

## 🏗️ Architecture

```
teeth_auth_project/
├── teeth-auth/
│   ├── training/              # Training scripts
│   │   ├── teeth_verification.py   # Main training & enrollment
│   │   └── export_onnx.py          # Model export
│   ├── server/                # FastAPI backend
│   │   ├── app.py                  # API endpoints
│   │   ├── checkpoints/            # Model weights (.pth)
│   │   └── templates.json          # Enrolled embeddings
│   ├── app/                   # React Native frontend
│   │   ├── App.tsx                 # Main app component
│   │   ├── components/             # UI components
│   │   └── lib/                    # API & utilities
│   └── test_server.py         # Server testing script
└── Teeth_Dataset/             # Training data (not included)
    ├── Training/
    ├── Testing/
    └── Validation/
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Node.js 14+
- Expo Go app (on mobile device)
- Git

### 1. Clone Repository

```bash
git clone https://github.com/devavijha/Teeth_Auth.git
cd Teeth_Auth
```

### 2. Setup Backend

```bash
cd teeth-auth

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install torch torchvision
pip install fastapi uvicorn pillow opencv-python scikit-learn numpy

# Note: You need to add the trained model (teeth_best.pth) to server/checkpoints/
# and templates.json to server/ directory
```

### 3. Setup Frontend

```bash
cd teeth-auth/app

# Install dependencies
npm install

# Note: Make sure to update the API URL in lib/api.ts with your server IP
```

### 4. Run the System

**Terminal 1 - Start Backend:**
```bash
cd teeth-auth
source .venv/bin/activate
python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
```

**Terminal 2 - Start Frontend:**
```bash
cd teeth-auth/app
npm start
```

Scan the QR code with Expo Go app on your phone.

## 📱 Using the App

1. **Grant camera permission** when prompted
2. **Position your teeth** within the frame overlay
3. **Capture Frame 1** - Take first photo
4. **Move mouth slightly** (open/close) for liveness detection
5. **Capture Frame 2** - Take second photo
6. Choose operation:
   - **1:N Identify**: Find your match from 130 enrolled subjects
   - **1:1 Verify**: Verify against a specific subject ID

## 🔬 Training Your Own Model

```bash
cd teeth-auth
source .venv/bin/activate

# Train model
python training/teeth_verification.py \
    --root ../Teeth_Dataset \
    --train \
    --epochs 30 \
    --batch_size 32 \
    --lr 0.0003

# Create enrollment templates
python training/teeth_verification.py \
    --root ../Teeth_Dataset \
    --enroll \
    --split Training \
    --out server/templates.json
```

## 🛠️ API Endpoints

### Health Check
```bash
GET /health
```

### 1:1 Verification
```bash
POST /verify_one
Body: 
  - image: File (JPEG/PNG)
  - subject_id: String

Response:
{
  "subject_id": "105",
  "score": 0.92,
  "threshold": 0.382,
  "accept": true,
  "message": "Verification successful"
}
```

### 1:N Identification
```bash
POST /identify_top1
Body:
  - image: File (JPEG/PNG)

Response:
{
  "best_subject_id": "105",
  "score": 0.88,
  "threshold": 0.382,
  "accept": true,
  "message": "Identified as 105",
  "top_matches": {
    "105": 0.88,
    "124": 0.76,
    "79": 0.72
  }
}
```

### Enrollment
```bash
POST /enroll
Body:
  - image: File (JPEG/PNG)
  - subject_id: String
```

## 📊 Model Performance

- **Training AUC**: 99.86%
- **Equal Error Rate (EER)**: 1.05%
- **EER Threshold**: 0.3819
- **Embedding Dimension**: 512
- **Architecture**: ResNet-18 (1-channel input)
- **Loss Function**: ArcFace (margin=0.35, scale=30)

## 🔐 Features

✅ Deep learning-based teeth feature extraction  
✅ ArcFace loss for discriminative embeddings  
✅ Liveness detection (two-frame verification)  
✅ Real-time identification (<1 second)  
✅ Cross-platform mobile app (iOS & Android)  
✅ RESTful API for easy integration  
✅ CLAHE preprocessing for image enhancement  
✅ ROI overlay for guided capture  

## 📝 Dataset Structure

```
Teeth_Dataset/
├── Training/
│   ├── CaS/         # Calculus
│   ├── CoS/         # Caries
│   ├── Gum/         # Gum disease
│   ├── MC/          # Mouth cancer
│   ├── OC/          # Oral cancer
│   ├── OLP/         # Oral lichen planus
│   └── OT/          # Other teeth
├── Testing/
└── Validation/
```

## 🔧 Configuration

### Backend (server/app.py)
- Modify `checkpoint_path` for model location
- Adjust `threshold` for verification sensitivity
- Change `device` for GPU usage

### Frontend (app/lib/api.ts)
- Update `API_BASE_URL` with your server IP
- For iOS simulator: `http://localhost:8000`
- For Android emulator: `http://10.0.2.2:8000`
- For physical device: `http://YOUR_IP:8000`

## 🐛 Troubleshooting

**Connection Error:**
- Ensure backend server is running
- Check firewall allows port 8000
- Verify you're on the same WiFi network
- Update API_BASE_URL in `lib/api.ts`

**Camera Not Working:**
- Grant camera permissions in device settings
- Restart Expo Go app
- Check camera access in phone settings

**Model Not Loading:**
- Verify `teeth_best.pth` exists in `server/checkpoints/`
- Check file size (should be ~44MB)
- Ensure PyTorch version compatibility

## 📄 License

MIT License - See LICENSE file for details

## 👤 Author

**Deva Vijha**
- GitHub: [@devavijha](https://github.com/devavijha)
- Repository: [Teeth_Auth](https://github.com/devavijha/Teeth_Auth)

## 🙏 Acknowledgments

- ResNet architecture from torchvision
- ArcFace loss implementation
- Teeth dataset contributors
- React Native & Expo teams

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@misc{teeth_auth_2025,
  author = {Deva Vijha},
  title = {Teeth-Based Biometric Authentication System},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/devavijha/Teeth_Auth}
}
```

---

⭐ Star this repo if you find it useful!
