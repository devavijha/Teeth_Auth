#!/usr/bin/env python3
"""
Export trained teeth verification model to ONNX format.
Includes instructions for TFLite conversion.
"""

import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class TeethEmbeddingNet(nn.Module):
    """ResNet-18 backbone with 512-D L2-normalized embedding."""
    
    def __init__(self, embedding_dim: int = 512):
        super().__init__()
        
        # Load ResNet-18 structure
        resnet = resnet18(weights=None)
        
        # First conv for 1-channel input
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        self.avgpool = resnet.avgpool
        
        # Embedding layer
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


def export_to_onnx(checkpoint_path: str, output_path: str):
    """Export PyTorch model to ONNX format."""
    
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    embedding_dim = checkpoint.get('embedding_dim', 512)
    print(f"Embedding dimension: {embedding_dim}")
    
    # Create model
    model = TeethEmbeddingNet(embedding_dim=embedding_dim)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, 1, 175, 175)
    
    # Export to ONNX
    print(f"\nExporting to ONNX: {output_path}")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['embedding'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'embedding': {0: 'batch_size'}
        }
    )
    
    print(f"✓ ONNX model saved to: {output_path}")
    print(f"\nModel details:")
    print(f"  Input shape: [batch_size, 1, 175, 175]")
    print(f"  Output shape: [batch_size, {embedding_dim}]")
    print(f"  Output: L2-normalized embedding vector")
    
    # Verify ONNX model
    try:
        import onnx
        import onnxruntime as ort
        
        # Check model
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print(f"\n✓ ONNX model validation passed")
        
        # Test inference
        ort_session = ort.InferenceSession(output_path)
        input_name = ort_session.get_inputs()[0].name
        output_name = ort_session.get_outputs()[0].name
        
        import numpy as np
        test_input = np.random.randn(1, 1, 175, 175).astype(np.float32)
        ort_output = ort_session.run([output_name], {input_name: test_input})
        
        print(f"✓ ONNX inference test passed")
        print(f"  Output shape: {ort_output[0].shape}")
        
    except ImportError:
        print("\n⚠ Install 'onnx' and 'onnxruntime' to verify the exported model")
    
    return output_path


def print_tflite_instructions(onnx_path: str):
    """Print instructions for converting ONNX to TFLite."""
    
    print("\n" + "=" * 80)
    print("TFLite Conversion Instructions")
    print("=" * 80)
    
    print("""
To convert the ONNX model to TFLite for mobile deployment:

Step 1: Install TensorFlow and conversion tools
-----------------------------------------------
pip install tensorflow onnx-tf

Step 2: Convert ONNX to TensorFlow SavedModel
----------------------------------------------
onnx-tf convert -i model.onnx -o model_tf

Step 3: Convert TensorFlow to TFLite
-------------------------------------
python <<EOF
import tensorflow as tf

# Load SavedModel
converter = tf.lite.TFLiteConverter.from_saved_model('model_tf')

# Optional: Apply optimizations
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Optional: Use float16 quantization (reduces model size by ~50%)
# converter.target_spec.supported_types = [tf.float16]

# Convert
tflite_model = converter.convert()

# Save
with open('model.tflite', 'wb') as f:
    f.write(tflite_model)

print("✓ TFLite model saved to model.tflite")
EOF

Step 4: Test TFLite model
--------------------------
python <<EOF
import tensorflow as tf
import numpy as np

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path='model.tflite')
interpreter.allocate_tensors()

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Test inference
test_input = np.random.randn(1, 1, 175, 175).astype(np.float32)
interpreter.set_tensor(input_details[0]['index'], test_input)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])

print(f"Output shape: {output.shape}")
print(f"Output (first 5 values): {output[0][:5]}")
EOF

Integration in React Native (Optional)
---------------------------------------
If you want to run inference on-device in the mobile app:

1. Install TensorFlow Lite for React Native:
   npm install @tensorflow/tfjs @tensorflow/tfjs-react-native

2. Add model file to app/assets/model.tflite

3. Load and run inference:
   import * as tf from '@tensorflow/tfjs';
   import '@tensorflow/tfjs-react-native';
   
   // Load model
   const model = await tf.loadGraphModel('file://model.tflite');
   
   // Preprocess image to [1, 1, 175, 175]
   const tensor = tf.browser.fromPixels(imageData, 1)
     .resizeBilinear([175, 175])
     .expandDims(0);
   
   // Run inference
   const embedding = model.predict(tensor);

Note: Server-side inference is recommended for better security and easier
model updates. On-device inference is optional for offline scenarios.
""")
    
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description='Export teeth verification model to ONNX')
    
    parser.add_argument('--checkpoint', type=str, 
                        default='server/checkpoints/teeth_best.pth',
                        help='Path to PyTorch checkpoint')
    parser.add_argument('--output', type=str, 
                        default='model.onnx',
                        help='Output path for ONNX model')
    
    args = parser.parse_args()
    
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"❌ ERROR: Checkpoint not found at {checkpoint_path}")
        print(f"\nTrain a model first:")
        print(f"  python training/teeth_verification.py --root ../Teeth_Dataset --train --epochs 30")
        return
    
    # Export to ONNX
    onnx_path = export_to_onnx(str(checkpoint_path), args.output)
    
    # Print TFLite conversion instructions
    print_tflite_instructions(onnx_path)


if __name__ == '__main__':
    main()
