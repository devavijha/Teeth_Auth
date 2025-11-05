"""
FastAPI server for teeth verification.
Provides endpoints for 1:1 verification and 1:N identification.
"""

import json
from pathlib import Path
from typing import Dict, Optional
import io

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import cv2
import numpy as np


# ============================================================================
# Model Definition (must match training code)
# ============================================================================

class TeethEmbeddingNet(nn.Module):
    """ResNet-18 backbone with 512-D L2-normalized embedding."""
    
    def __init__(self, embedding_dim: int = 512):
        super().__init__()
        
        resnet = resnet18(weights=None)
        
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        self.avgpool = resnet.avgpool
        
        self.embedding = nn.Linear(512, embedding_dim)
        self.embedding_dim = embedding_dim
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        x = self.embedding(x)
        x = F.normalize(x, p=2, dim=1)
        
        return x


# ============================================================================
# Preprocessing (must match training)
# ============================================================================

def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """
    Apply same preprocessing as training:
    1. Convert to grayscale
    2. CLAHE (clip=2.0, tiles=8x8)
    3. Resize to 175x175
    4. Normalize (mean=0.5, std=0.5)
    """
    # Load image
    img = Image.open(io.BytesIO(image_bytes))
    img = np.array(img)
    
    # Convert to grayscale
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)
    
    # Resize
    img = cv2.resize(img, (175, 175))
    
    # Convert to tensor and normalize
    img = torch.from_numpy(img).float() / 255.0
    img = (img - 0.5) / 0.5
    
    # Add batch and channel dimensions
    img = img.unsqueeze(0).unsqueeze(0)
    
    return img


# ============================================================================
# Application State
# ============================================================================

class ServerState:
    """Global state for model and templates."""
    
    def __init__(self):
        self.model: Optional[nn.Module] = None
        self.templates: Dict[str, list] = {}
        self.threshold: float = 0.5
        self.embedding_dim: int = 512
        self.device: torch.device = torch.device('cpu')
        self.initialized: bool = False


state = ServerState()


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="Teeth Verification API",
    description="Biometric authentication using dental patterns",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Load model and templates on server startup."""
    print("Starting Teeth Verification Server...")
    print("=" * 80)
    
    # Set device
    state.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {state.device}")
    
    # Load checkpoint
    checkpoint_path = Path('server/checkpoints/teeth_best.pth')
    if not checkpoint_path.exists():
        print(f"⚠ WARNING: Checkpoint not found at {checkpoint_path}")
        print("  Please train a model first:")
        print("  python training/teeth_verification.py --root ../Teeth_Dataset --train")
        return
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=state.device, weights_only=False)
        state.embedding_dim = checkpoint.get('embedding_dim', 512)
        
        # Load model
        state.model = TeethEmbeddingNet(embedding_dim=state.embedding_dim)
        state.model.load_state_dict(checkpoint['model_state_dict'])
        state.model.to(state.device)
        state.model.eval()
        
        print(f"✓ Loaded model from epoch {checkpoint['epoch']}")
        print(f"  Embedding dimension: {state.embedding_dim}")
        print(f"  Training AUC: {checkpoint.get('auc', 0):.4f}")
        print(f"  Training EER: {checkpoint.get('eer', 0)*100:.2f}%")
        
        # Load templates
        templates_path = Path('server/templates.json')
        if templates_path.exists():
            with open(templates_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            state.templates = {k: torch.tensor(v, device=state.device) for k, v in data['templates'].items()}
            state.threshold = data.get('thr_eer', checkpoint.get('thr_eer', 0.5))
            
            print(f"✓ Loaded {len(state.templates)} enrollment templates")
            print(f"  EER threshold: {state.threshold:.4f}")
        else:
            print(f"⚠ WARNING: Templates not found at {templates_path}")
            print("  Please create enrollment templates:")
            print("  python training/teeth_verification.py --root ../Teeth_Dataset --enroll --split Training")
        
        state.initialized = True
        print("=" * 80)
        print("✓ Server ready!")
        
    except Exception as e:
        print(f"❌ ERROR during startup: {e}")
        raise


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "Teeth Verification API",
        "version": "1.0.0",
        "status": "running" if state.initialized else "not initialized"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy" if state.initialized else "unhealthy",
        "model_loaded": state.model is not None,
        "templates_loaded": len(state.templates) > 0,
        "num_templates": len(state.templates),
        "threshold": state.threshold,
        "device": str(state.device)
    }


@app.post("/verify_one")
async def verify_one(
    image: UploadFile = File(...),
    subject_id: str = Form(...)
):
    """
    1:1 Verification: Check if image matches enrolled template for given subject.
    
    Args:
        image: Teeth image file (JPEG/PNG)
        subject_id: Subject ID to verify against
    
    Returns:
        {
            "subject_id": str,
            "score": float (cosine similarity, 0-1),
            "threshold": float,
            "accept": bool,
            "message": str
        }
    """
    if not state.initialized or state.model is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    
    # Check if subject exists in templates
    if subject_id not in state.templates:
        raise HTTPException(
            status_code=404,
            detail=f"Subject '{subject_id}' not found in enrollment database"
        )
    
    try:
        # Read and preprocess image
        image_bytes = await image.read()
        img_tensor = preprocess_image(image_bytes).to(state.device)
        
        # Extract embedding
        with torch.no_grad():
            embedding = state.model(img_tensor).squeeze(0)
        
        # Get enrolled template
        template = state.templates[subject_id]
        
        # Compute cosine similarity
        score = F.cosine_similarity(embedding.unsqueeze(0), template.unsqueeze(0)).item()
        
        # Decision
        accept = score >= state.threshold
        
        return {
            "subject_id": subject_id,
            "score": float(score),
            "threshold": float(state.threshold),
            "accept": accept,
            "message": "Verification successful" if accept else "Verification failed"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@app.post("/identify_top1")
async def identify_top1(image: UploadFile = File(...)):
    """
    1:N Identification: Find best matching subject from enrollment database.
    
    Args:
        image: Teeth image file (JPEG/PNG)
    
    Returns:
        {
            "best_subject_id": str,
            "score": float,
            "threshold": float,
            "accept": bool,
            "all_scores": dict (optional, top 5 matches)
        }
    """
    if not state.initialized or state.model is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    
    if len(state.templates) == 0:
        raise HTTPException(status_code=503, detail="No enrollment templates available")
    
    try:
        # Read and preprocess image
        image_bytes = await image.read()
        img_tensor = preprocess_image(image_bytes).to(state.device)
        
        # Extract embedding
        with torch.no_grad():
            embedding = state.model(img_tensor).squeeze(0)
        
        # Compute similarity with all templates
        scores = {}
        for subject_id, template in state.templates.items():
            score = F.cosine_similarity(embedding.unsqueeze(0), template.unsqueeze(0)).item()
            scores[subject_id] = score
        
        # Find best match
        best_subject_id = max(scores, key=scores.get)
        best_score = scores[best_subject_id]
        
        # Decision
        accept = best_score >= state.threshold
        
        # Get top 5 matches
        top_matches = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)[:5])
        
        return {
            "best_subject_id": best_subject_id,
            "score": float(best_score),
            "threshold": float(state.threshold),
            "accept": accept,
            "message": f"Identified as {best_subject_id}" if accept else "No match found",
            "top_matches": {k: float(v) for k, v in top_matches.items()}
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@app.post("/enroll")
async def enroll(
    image: UploadFile = File(...),
    subject_id: str = Form(...)
):
    """
    Enroll a new subject or update existing template.
    
    Args:
        image: Teeth image file (JPEG/PNG)
        subject_id: Subject ID to enroll
    
    Returns:
        {
            "subject_id": str,
            "message": str
        }
    """
    if not state.initialized or state.model is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    
    try:
        # Read and preprocess image
        image_bytes = await image.read()
        img_tensor = preprocess_image(image_bytes).to(state.device)
        
        # Extract embedding
        with torch.no_grad():
            embedding = state.model(img_tensor).squeeze(0)
        
        # Store template
        state.templates[subject_id] = embedding
        
        # Save to disk
        templates_path = Path('server/templates.json')
        templates_data = {
            'embedding_dim': state.embedding_dim,
            'thr_eer': state.threshold,
            'templates': {k: v.cpu().numpy().tolist() for k, v in state.templates.items()}
        }
        
        with open(templates_path, 'w', encoding='utf-8') as f:
            json.dump(templates_data, f, indent=2)
        
        return {
            "subject_id": subject_id,
            "message": f"Successfully enrolled subject {subject_id}"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enrollment error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
