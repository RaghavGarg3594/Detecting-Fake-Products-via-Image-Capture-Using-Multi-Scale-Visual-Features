"""
Grad-CAM Interpretability Analysis
==================================
Generates heatmaps over the original macro photographs to highlight 
which microstructural regions the model is focusing on to distinguish 
cookies from biscuits.

This satisfies Section 8.6 of the Project Methodology.

Requirements:
    pip install pytorch-grad-cam
"""

import os
import sys
import numpy as np
import torch
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image
from torchvision import transforms

# ──── Configuration ────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = [
    "biscuit_fresh", "biscuit_mid", "biscuit_old",
    "cookie_fresh", "cookie_mid", "cookie_old"
]

def load_model():
    """Load the trained ResNet-50 model."""
    import timm
    model = timm.create_model("resnet50", pretrained=False, num_classes=6)
    model_path = MODELS_DIR / "best_model.pth"
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}. Train the model first.")
        sys.exit(1)
    
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()
    return model

def get_target_layer(model):
    """Get the target layer for Grad-CAM (the last convolutional layer in ResNet50)."""
    # In timm's ResNet50, the last block is layer4
    return [model.layer4[-1]]

def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

def generate_cam(model, target_layers, img_path):
    """Generate Grad-CAM for a single image."""
    transform = get_transform()
    
    # Load and transform image
    img = Image.open(img_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(DEVICE)
    
    # Get original image for overlay (resized to 224x224 and normalized to [0, 1])
    rgb_img = np.array(img.resize((224, 224))) / 255.0
    
    # Initialize CAM object
    cam = GradCAM(model=model, target_layers=target_layers)
    
    # Generate CAM
    targets = None # Use the highest scoring class
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0, :]
    
    # Overlay CAM on original image
    cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    
    # Get prediction
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.softmax(output, dim=1)
        pred_idx = output.argmax(dim=1).item()
        pred_class = CLASS_NAMES[pred_idx]
        pred_prob = prob[0, pred_idx].item()
        
    return rgb_img, cam_image, pred_class, pred_prob

def run_analysis(num_samples=4):
    """Run Grad-CAM analysis on a sample of test images."""
    print("=" * 60)
    print("GRAD-CAM MICROSTRUCTURAL ANALYSIS")
    print("=" * 60)
    
    model = load_model()
    target_layers = get_target_layer(model)
    
    # Load test split
    test_csv = SPLITS_DIR / "test.csv"
    if not test_csv.exists():
        print("Test split not found.")
        return
        
    df = pd.read_csv(test_csv)
    
    # Select samples (one from each class, front and back if possible)
    samples = df.sample(min(num_samples * 2, len(df)))
    
    fig, axes = plt.subplots(num_samples, 2, figsize=(10, 4 * num_samples))
    
    sample_idx = 0
    for _, row in samples.iterrows():
        if sample_idx >= num_samples:
            break
            
        true_class = f"{row['item']}_{row['label_bucket']}"
        if true_class not in CLASS_NAMES:
            continue
            
        img_path = PROCESSED_DIR / row["person"] / row["zoom_level"] / row["item"] / Path(row["filepath"]).name
        if not img_path.exists():
            img_path = PROJECT_ROOT / row["filepath"]
            
        if not img_path.exists():
            continue
            
        rgb_img, cam_img, pred_class, pred_prob = generate_cam(model, target_layers, str(img_path))
        
        # Plot original
        ax_orig = axes[sample_idx, 0]
        ax_orig.imshow(rgb_img)
        ax_orig.set_title(f"Original\nTrue: {true_class}")
        ax_orig.axis("off")
        
        # Plot CAM
        color = "green" if true_class == pred_class else "red"
        ax_cam = axes[sample_idx, 1]
        ax_cam.imshow(cam_img)
        ax_cam.set_title(f"Grad-CAM\nPred: {pred_class} ({pred_prob:.2f})", color=color)
        ax_cam.axis("off")
        
        sample_idx += 1
        
    plt.tight_layout()
    save_path = RESULTS_DIR / "gradcam_analysis.png"
    plt.savefig(save_path, dpi=150)
    print(f"✅ Grad-CAM analysis saved to {save_path}")

if __name__ == "__main__":
    run_analysis()
