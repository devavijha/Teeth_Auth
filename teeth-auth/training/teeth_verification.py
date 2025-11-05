#!/usr/bin/env python3
"""
Teeth verification training with ResNet-18 + ArcFace loss.
Includes training, evaluation (ROC/AUC/EER), and enrollment.
"""

import argparse
import json
from pathlib import Path
from typing import Optional
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc


# ============================================================================
# Dataset & Preprocessing
# ============================================================================

class TeethDataset(Dataset):
    """Dataset for teeth images with subject labels."""
    
    def __init__(self, root: Path, split: str, transform=None):
        self.root = root / split
        self.transform = transform
        self.samples = []
        self.subject_to_label = {}
        self.label_to_subject = {}
        
        # Collect all images
        for subdir in self.root.iterdir():
            if not subdir.is_dir():
                continue
            for img_path in subdir.glob('*.jpg'):
                subject_id = self._extract_subject_id(img_path.name)
                if subject_id:
                    self.samples.append((img_path, subject_id))
        
        # Create subject ID to label mapping
        unique_subjects = sorted(set(s[1] for s in self.samples))
        self.subject_to_label = {sid: idx for idx, sid in enumerate(unique_subjects)}
        self.label_to_subject = {idx: sid for sid, idx in self.subject_to_label.items()}
        
        # Replace subject IDs with numeric labels
        self.samples = [(path, self.subject_to_label[sid]) for path, sid in self.samples]
        
        print(f"Loaded {len(self.samples)} images from {len(unique_subjects)} subjects")
    
    @staticmethod
    def _extract_subject_id(filename: str) -> Optional[str]:
        """Extract subject ID from a_<ID>_*.jpg"""
        parts = filename.split('_')
        if len(parts) >= 2 and parts[0] == 'a':
            return parts[1]
        return None
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        img = Image.open(img_path)
        
        if self.transform:
            img = self.transform(img)
        
        return img, label


def get_preprocessing_transform(train: bool = False):
    """
    Preprocessing pipeline:
    1. Convert to grayscale
    2. Apply CLAHE (clip_limit=2.0, tile_grid_size=(8,8))
    3. Resize to 175x175
    4. Convert to tensor
    5. Normalize with mean=0.5, std=0.5
    """
    class GrayscaleCLAHE:
        def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
            self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        
        def __call__(self, img):
            # Convert PIL to numpy
            if isinstance(img, Image.Image):
                img = np.array(img)
            
            # Convert to grayscale if needed
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            
            # Apply CLAHE
            img = self.clahe.apply(img)
            
            # Convert back to PIL
            return Image.fromarray(img)
    
    transform_list = [
        GrayscaleCLAHE(clip_limit=2.0, tile_grid_size=(8, 8)),
        transforms.Resize((175, 175)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ]
    
    # Optional augmentation for training
    if train:
        transform_list.insert(1, transforms.RandomHorizontalFlip(p=0.5))
        transform_list.insert(2, transforms.RandomRotation(degrees=5))
    
    return transforms.Compose(transform_list)


# ============================================================================
# Model Architecture
# ============================================================================

class TeethEmbeddingNet(nn.Module):
    """ResNet-18 backbone with 512-D L2-normalized embedding."""
    
    def __init__(self, embedding_dim: int = 512):
        super().__init__()
        
        # Load ResNet-18 and modify first conv for 1-channel input
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        
        # Change first conv layer: 3-channel -> 1-channel input
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # Initialize with average of pretrained weights
        with torch.no_grad():
            self.conv1.weight = nn.Parameter(resnet.conv1.weight.mean(dim=1, keepdim=True))
        
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        self.avgpool = resnet.avgpool
        
        # Replace FC with embedding layer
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
        
        # L2 normalization
        x = F.normalize(x, p=2, dim=1)
        
        return x


class ArcMarginProduct(nn.Module):
    """
    ArcFace: Additive Angular Margin Loss
    Paper: https://arxiv.org/abs/1801.07698
    """
    
    def __init__(self, in_features: int, out_features: int, s: float = 30.0, m: float = 0.35):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s  # scale
        self.m = m  # margin
        
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
    
    def forward(self, embeddings, labels):
        # Normalize weight
        weight_norm = F.normalize(self.weight, p=2, dim=1)
        
        # Cosine similarity
        cosine = F.linear(embeddings, weight_norm)
        cosine = cosine.clamp(-1, 1)
        
        # Get target logit
        theta = torch.acos(cosine)
        
        # Add margin to target class
        target_logit = torch.cos(theta + self.m)
        
        # Create one-hot encoding
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)
        
        # Apply margin
        output = (one_hot * target_logit) + ((1.0 - one_hot) * cosine)
        output *= self.s
        
        return output


# ============================================================================
# Training
# ============================================================================

def train_epoch(model, arcface, dataloader, optimizer, device):
    """Train for one epoch."""
    model.train()
    arcface.train()
    
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward
        embeddings = model(images)
        logits = arcface(embeddings, labels)
        
        loss = F.cross_entropy(logits, labels)
        
        # Backward
        loss.backward()
        optimizer.step()
        
        # Stats
        total_loss += loss.item()
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


@torch.no_grad()
def extract_embeddings(model, dataloader, device):
    """Extract embeddings and labels from dataloader."""
    model.eval()
    
    embeddings_list = []
    labels_list = []
    
    for images, labels in tqdm(dataloader, desc='Extracting embeddings'):
        images = images.to(device)
        embeddings = model(images)
        
        embeddings_list.append(embeddings.cpu())
        labels_list.append(labels)
    
    embeddings = torch.cat(embeddings_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    
    return embeddings, labels


def compute_roc_metrics(embeddings, labels):
    """
    Compute ROC curve, AUC, and EER from embeddings.
    
    Returns:
        auc_score: Area under ROC curve
        eer: Equal Error Rate
        thr_eer: Threshold at EER
        fpr: False positive rates
        tpr: True positive rates
        thresholds: Decision thresholds
    """
    # Compute all pairwise cosine similarities
    similarities = F.cosine_similarity(embeddings.unsqueeze(1), embeddings.unsqueeze(0), dim=2)
    
    # Create labels for pairs (1 = same subject, 0 = different)
    labels_matrix = labels.unsqueeze(1) == labels.unsqueeze(0)
    
    # Remove diagonal (self-comparisons)
    mask = ~torch.eye(len(labels), dtype=torch.bool)
    pair_similarities = similarities[mask].cpu().numpy()
    pair_labels = labels_matrix[mask].cpu().numpy()
    
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(pair_labels, pair_similarities)
    auc_score = auc(fpr, tpr)
    
    # Compute EER (where FPR = FNR = 1 - TPR)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = fpr[eer_idx]
    thr_eer = thresholds[eer_idx]
    
    return auc_score, eer, thr_eer, fpr, tpr, thresholds


def evaluate(model, dataloader, device):
    """Evaluate model and compute verification metrics."""
    print("\nEvaluating...")
    
    embeddings, labels = extract_embeddings(model, dataloader, device)
    auc_score, eer, thr_eer, fpr, tpr, _ = compute_roc_metrics(embeddings, labels)
    
    # Find TAR at specific FAR values
    tar_at_far = {}
    for far_target in [0.001, 0.01, 0.1]:
        idx = np.where(fpr <= far_target)[0]
        if len(idx) > 0:
            tar_at_far[far_target] = tpr[idx[-1]]
        else:
            tar_at_far[far_target] = 0.0
    
    print("\nVerification Metrics:")
    print(f"  AUC: {auc_score:.4f}")
    print(f"  EER: {eer*100:.2f}% @ threshold={thr_eer:.4f}")
    print(f"  TAR @ FAR=0.1%: {tar_at_far[0.001]*100:.2f}%")
    print(f"  TAR @ FAR=1.0%: {tar_at_far[0.01]*100:.2f}%")
    print(f"  TAR @ FAR=10%: {tar_at_far[0.1]*100:.2f}%")
    
    return auc_score, eer, thr_eer


def train(args):
    """Main training loop."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create datasets
    train_transform = get_preprocessing_transform(train=True)
    val_transform = get_preprocessing_transform(train=False)
    
    train_dataset = TeethDataset(Path(args.root), 'Training', transform=train_transform)
    val_dataset = TeethDataset(Path(args.root), 'Validation', transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    num_classes = len(train_dataset.subject_to_label)
    print(f"Number of training subjects: {num_classes}")
    
    # Create model
    model = TeethEmbeddingNet(embedding_dim=512).to(device)
    arcface = ArcMarginProduct(in_features=512, out_features=num_classes, s=30.0, m=0.35).to(device)
    
    # Optimizer
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(arcface.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    # Training loop
    best_auc = 0.0
    best_thr_eer = 0.5
    
    checkpoint_dir = Path('server/checkpoints')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("=" * 80)
        
        # Train
        train_loss, train_acc = train_epoch(model, arcface, train_loader, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        # Validate every 2 epochs
        if epoch % 2 == 0:
            auc_score, eer, thr_eer = evaluate(model, val_loader, device)
            
            # Save best model
            if auc_score > best_auc:
                best_auc = auc_score
                best_thr_eer = thr_eer
                
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'embedding_dim': 512,
                    'num_classes': num_classes,
                    'auc': auc_score,
                    'eer': eer,
                    'thr_eer': thr_eer,
                    'subject_to_label': train_dataset.subject_to_label,
                    'label_to_subject': train_dataset.label_to_subject,
                }
                
                save_path = checkpoint_dir / 'teeth_best.pth'
                torch.save(checkpoint, save_path)
                print(f"\n✓ Saved best model to {save_path} (AUC={auc_score:.4f}, EER={eer*100:.2f}%)")
        
        scheduler.step()
    
    print("\n" + "=" * 80)
    print(f"Training completed! Best AUC: {best_auc:.4f}, Threshold@EER: {best_thr_eer:.4f}")


# ============================================================================
# Evaluation
# ============================================================================

def eval_model(args):
    """Evaluate trained model on test set."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    checkpoint_path = Path('server/checkpoints/teeth_best.pth')
    if not checkpoint_path.exists():
        print(f"❌ ERROR: Checkpoint not found at {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"Training AUC: {checkpoint['auc']:.4f}, EER: {checkpoint['eer']*100:.2f}%")
    
    # Create model
    model = TeethEmbeddingNet(embedding_dim=checkpoint['embedding_dim']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Load test dataset
    test_transform = get_preprocessing_transform(train=False)
    test_dataset = TeethDataset(Path(args.root), args.split, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Evaluate
    print(f"\nEvaluating on {args.split} set...")
    _, eer, thr_eer = evaluate(model, test_loader, device)
    print(f"EER: {eer*100:.2f}% @ threshold={thr_eer:.4f}")


# ============================================================================
# Enrollment
# ============================================================================

def enroll_templates(args):
    """Create enrollment templates by averaging embeddings per subject."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    checkpoint_path = Path('server/checkpoints/teeth_best.pth')
    if not checkpoint_path.exists():
        print(f"❌ ERROR: Checkpoint not found at {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    # Create model
    model = TeethEmbeddingNet(embedding_dim=checkpoint['embedding_dim']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Load enrollment dataset
    enroll_transform = get_preprocessing_transform(train=False)
    enroll_dataset = TeethDataset(Path(args.root), args.split, transform=enroll_transform)
    enroll_loader = DataLoader(enroll_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Extract embeddings
    print(f"\nExtracting embeddings from {args.split} set...")
    embeddings, labels = extract_embeddings(model, enroll_loader, device)
    
    # Compute mean embedding per subject
    templates = {}
    unique_labels = labels.unique()
    
    for label in unique_labels:
        mask = labels == label
        subject_embeddings = embeddings[mask]
        mean_embedding = subject_embeddings.mean(dim=0)
        # Normalize
        mean_embedding = F.normalize(mean_embedding.unsqueeze(0), p=2, dim=1).squeeze(0)
        
        subject_id = enroll_dataset.label_to_subject[label.item()]
        templates[subject_id] = mean_embedding.cpu().numpy().tolist()
    
    print(f"Created {len(templates)} templates")
    
    # Save to JSON
    output = {
        'embedding_dim': checkpoint['embedding_dim'],
        'thr_eer': float(checkpoint['thr_eer']),
        'templates': templates
    }
    
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n✓ Saved templates to {output_path}")
    print(f"   Embedding dimension: {output['embedding_dim']}")
    print(f"   EER threshold: {output['thr_eer']:.4f}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Teeth verification training and evaluation')
    
    parser.add_argument('--root', type=str, required=True,
                        help='Root directory of dataset')
    
    # Mode
    parser.add_argument('--train', action='store_true',
                        help='Train model')
    parser.add_argument('--eval', action='store_true',
                        help='Evaluate model')
    parser.add_argument('--enroll', action='store_true',
                        help='Create enrollment templates')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='Weight decay')
    
    # Evaluation parameters
    parser.add_argument('--split', type=str, default='Testing',
                        help='Dataset split for evaluation/enrollment')
    
    # Enrollment parameters
    parser.add_argument('--out', type=str, default='server/templates.json',
                        help='Output path for enrollment templates')
    
    args = parser.parse_args()
    
    if args.train:
        train(args)
    elif args.eval:
        eval_model(args)
    elif args.enroll:
        enroll_templates(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
