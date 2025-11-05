# Teeth-Based Authentication System

A complete biometric authentication system using dental patterns for 1:1 verification and 1:N identification.

## Architecture

- **Training**: PyTorch with ResNet-18 backbone, ArcFace loss (m=0.35, s=30), 512-D L2-normalized embeddings
- **Preprocessing**: Grayscale → CLAHE (clip=2.0, tiles=8×8) → Resize 175×175 → Normalize (mean=0.5, std=0.5)
- **Server**: FastAPI with ONNX/PyTorch inference, cosine similarity matching
- **Mobile App**: React Native (Expo) with ROI overlay and 2-frame liveness detection

## Setup

### 1. Install Dependencies

```bash
cd teeth-auth
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Validate Dataset

Ensure your dataset follows the structure:
```
Teeth_Dataset/
  Training/
    CaS/
    CoS/
    ...
  Validation/
  Testing/
```

Files must be named: `a_<SUBJECT_ID>_*.jpg` (e.g., `a_001_01.jpg`, `a_001_02.jpg`)

Check for subject overlap across splits:
```bash
python training/data_tools.py --root ../Teeth_Dataset --check
```

### 3. Train Model

```bash
python training/teeth_verification.py \
  --root ../Teeth_Dataset \
  --train \
  --epochs 30 \
  --batch_size 64 \
  --lr 3e-4
```

Training automatically:
- Saves best model to `server/checkpoints/teeth_best.pth`
- Includes EER threshold (`thr_eer`) in checkpoint
- Validates every 2 epochs and computes ROC/AUC/EER

### 4. Evaluate on Test Set

```bash
python training/teeth_verification.py \
  --root ../Teeth_Dataset \
  --eval \
  --split Testing
```

Outputs:
- AUC (Area Under ROC Curve)
- EER (Equal Error Rate) and corresponding threshold
- TAR @ FAR=0.1%, 1%

### 5. Enroll Templates

Create enrollment database from Training set:

```bash
python training/teeth_verification.py \
  --root ../Teeth_Dataset \
  --enroll \
  --split Training \
  --out server/templates.json
```

This generates `server/templates.json`:
```json
{
  "embedding_dim": 512,
  "thr_eer": 0.723,
  "templates": {
    "001": [0.021, -0.043, ...],
    "002": [...],
    ...
  }
}
```

### 6. Start Verification Server

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

API Endpoints:
- `POST /verify_one` - 1:1 verification (image + subject_id)
- `POST /identify_top1` - 1:N identification (image only)
- `GET /health` - Server status

Test with curl:
```bash
curl -X POST http://localhost:8000/verify_one \
  -F "image=@test_image.jpg" \
  -F "subject_id=001"
```

### 7. Run Mobile App

```bash
cd app
npm install
npx expo start
```

Then:
- Press `i` for iOS simulator
- Press `a` for Android emulator
- Scan QR code with Expo Go app

Update API URL in `app/lib/api.ts` to your server IP.

## Optional: ONNX Export

Export trained model to ONNX for cross-platform deployment:

```bash
python training/export_onnx.py
```

For TFLite conversion (mobile deployment):
```bash
# Install TensorFlow
pip install tensorflow onnx-tf

# Convert ONNX → TF SavedModel
onnx-tf convert -i model.onnx -o model_tf

# Convert TF → TFLite
python -c "
import tensorflow as tf
converter = tf.lite.TFLiteConverter.from_saved_model('model_tf')
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
open('model.tflite', 'wb').write(tflite_model)
"
```

## Understanding EER Threshold

The **Equal Error Rate (EER)** threshold is computed during validation where:
- **False Accept Rate (FAR)** = % of impostor pairs wrongly accepted
- **False Reject Rate (FRR)** = % of genuine pairs wrongly rejected
- **EER** = point where FAR = FRR

### Threshold Tuning for Production

The EER threshold provides a **balanced** starting point. Adjust based on security vs. usability:

| Use Case | Recommendation | Example Threshold |
|----------|---------------|-------------------|
| High Security (banking) | Set threshold > EER to reduce FAR | EER + 0.05 |
| Balanced (phone unlock) | Use EER threshold | EER |
| User Friendly (app login) | Set threshold < EER to reduce FRR | EER - 0.05 |

Monitor false rates in production and adjust accordingly.

### Multi-Frame Score Fusion

For improved accuracy, capture 2+ frames and average embeddings:

```python
emb1 = model.infer(frame1)
emb2 = model.infer(frame2)
template = F.normalize((emb1 + emb2) / 2, dim=1)
score = F.cosine_similarity(template, enrolled_template)
```

Or use **max score** across frames to handle occlusions.

## Security Considerations

### 1. Privacy & Consent
- Display clear consent dialog before capturing dental images
- Explain data usage and storage policies
- Provide opt-out mechanisms

### 2. Template Security
- Encrypt `templates.json` at rest (AES-256)
- Use HTTPS/TLS for all API communication
- Consider storing templates in secure enclave (iOS/Android)
- Implement rate limiting on verification attempts

### 3. Liveness Detection
Current implementation uses basic 2-frame motion detection. For production:
- Increase to 3-5 frames with random prompts
- Add texture analysis (LBP, frequency domain)
- Detect screen replay attacks (moiré patterns)
- Consider depth sensing (if available)

### 4. Fallback Authentication
Always provide alternative methods:
- PIN/Password fallback
- OTP via SMS/Email
- Biometric alternatives (fingerprint, face)

### 5. Bias & Fairness Testing
Test across diverse demographics:
- Age groups (children, elderly)
- Dental conditions (braces, missing teeth, dentures)
- Lighting conditions (indoor, outdoor, low-light)
- Facial hair (beards, mustaches)

### 6. Attack Scenarios
- **Presentation attacks**: Photos, videos, 3D models
- **Replay attacks**: Captured previous auth sessions
- **Data poisoning**: Malicious enrollment templates
- **Model inversion**: Attempting to reconstruct dental images from embeddings

Mitigations:
- Challenge-response during capture
- Secure boot for mobile app
- Regular model updates
- Anomaly detection on embedding distributions

## Dataset Requirements

For production deployment:
- **Minimum subjects**: 500+ individuals
- **Samples per subject**: 10+ in varied conditions
- **Person-disjoint splits**: No subject overlap between Train/Val/Test
- **Diversity**: Age, gender, ethnicity, dental conditions
- **Conditions**: Lighting variations, expressions (smile, neutral, open mouth)

## Performance Benchmarks

Typical metrics on well-curated datasets:

| Metric | Expected Range |
|--------|----------------|
| AUC | 0.95 - 0.99 |
| EER | 2% - 8% |
| TAR @ FAR=0.1% | 85% - 95% |
| Inference Time (CPU) | 50-100ms |
| Inference Time (GPU) | 5-15ms |

## Troubleshooting

### Training Issues
- **Loss not decreasing**: Reduce learning rate to 1e-4
- **Overfitting**: Increase weight decay to 1e-3, add dropout
- **Low AUC**: Check data quality, increase embedding dimension to 1024

### Server Issues
- **Slow inference**: Use GPU (change `device='cuda'`), reduce image size
- **Memory errors**: Reduce batch processing, use float16 precision

### App Issues
- **Camera not working**: Check permissions in app.json
- **API timeout**: Increase timeout in api.ts, check server logs
- **False rejections**: Lower threshold, improve lighting guidance

## Citations

- ResNet: He et al., "Deep Residual Learning for Image Recognition", CVPR 2016
- ArcFace: Deng et al., "ArcFace: Additive Angular Margin Loss for Deep Face Recognition", CVPR 2019
- CLAHE: Pizer et al., "Adaptive Histogram Equalization and Its Variations", CVGIP 1987

## License

For research and educational purposes. Ensure compliance with biometric data regulations (GDPR, CCPA, BIPA) before production deployment.
