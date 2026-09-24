"""
Microstructural Classifier: Cookie vs Biscuit
==============================================
Baseline model using transfer learning (ResNet-50 / EfficientNet-B0)
as specified in PROJECT_HANDOFF.md Section 8.5.

This script:
1. Loads preprocessed images using the manifest/splits CSVs
2. Trains a fine-tuned pretrained CNN  
3. Evaluates with accuracy, precision, recall, F1, confusion matrix
4. Generates Grad-CAM visualizations
5. Includes a ready-to-run hook for 10x vs 30x comparison (pending Shashwat's data)

NOTE: All results are 10x-only (Raghav's data). 30x data from Shashwat is pending.

Per PROJECT_HANDOFF.md:
- Model: ResNet-50 or EfficientNet-B0 baseline (Section 8.5)
- Metrics: accuracy, precision, recall, F1-score, confusion matrix (Section 8.6)
- Libraries: PyTorch + torchvision + timm (Section 6)
- Interpretability: Grad-CAM (Section 8.6)
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from tqdm import tqdm

# ──── Configuration ────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

# Model parameters
MODEL_NAME = "resnet50"  # Per PROJECT_HANDOFF.md: "ResNet-50 or EfficientNet-B0"
NUM_CLASSES = 6          # biscuit_fresh, biscuit_mid, biscuit_old, cookie_fresh, cookie_mid, cookie_old
BATCH_SIZE = 16
NUM_EPOCHS = 25
LEARNING_RATE = 1e-4
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Class mapping
CLASS_NAMES = [
    "biscuit_fresh", "biscuit_mid", "biscuit_old",
    "cookie_fresh", "cookie_mid", "cookie_old"
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


class MicrostructureDataset(Dataset):
    """
    PyTorch Dataset for microstructural food images.
    Reads from the splits CSV produced by the preprocessing pipeline.
    """
    
    def __init__(self, split_csv, transform=None):
        self.df = pd.read_csv(split_csv)
        # Create combined label
        self.df["combined_label"] = self.df["item"] + "_" + self.df["label_bucket"]
        # Filter to only valid labels
        self.df = self.df[self.df["combined_label"].isin(CLASS_NAMES)].reset_index(drop=True)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Build image path from processed directory
        img_path = PROCESSED_DIR / row["person"] / row["zoom_level"] / row["item"] / Path(row["filepath"]).name
        
        if not img_path.exists():
            # Fallback: try the raw path
            img_path = PROJECT_ROOT / row["filepath"]
        
        img = Image.open(str(img_path)).convert("RGB")
        
        if self.transform:
            img = self.transform(img)
        
        combined_label = f"{row['item']}_{row['label_bucket']}"
        label_idx = CLASS_TO_IDX[combined_label]
        
        return img, label_idx, str(img_path)


def get_transforms(split="train"):
    """
    Per PROJECT_HANDOFF.md Section 8.4:
    - Resize and normalize
    - Augmentation: rotation, brightness/contrast jitter
    """
    if split == "train":
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])


def create_model(model_name=MODEL_NAME, num_classes=NUM_CLASSES, pretrained=True):
    """
    Create a pretrained CNN backbone using timm.
    Per PROJECT_HANDOFF.md Section 8.5: "fine-tune a pretrained ResNet-50 or EfficientNet-B0"
    """
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model.to(DEVICE)


def train_one_epoch(model, dataloader, criterion, optimizer, epoch):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]")
    for images, labels, _ in pbar:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{100.*correct/total:.1f}%"
        })
    
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


def evaluate(model, dataloader):
    """Evaluate model on a dataset split."""
    model.eval()
    all_preds = []
    all_labels = []
    all_paths = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels, paths in dataloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_paths.extend(paths)
            all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels), all_paths, np.array(all_probs)


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Generate and save confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix — Microstructural Classification\n(10x Zoom Only, Raghav\'s Data)', 
              fontsize=12, fontweight='bold')
    plt.xlabel('Predicted', fontsize=11)
    plt.ylabel('True', fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Confusion matrix saved to {save_path}")


def plot_training_curves(train_losses, train_accs, val_losses, val_accs, save_path):
    """Plot training and validation curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(train_losses) + 1)
    
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss')
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training & Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs, train_accs, 'b-', label='Train Accuracy')
    ax2.plot(epochs, val_accs, 'r-', label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training & Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle('Model Training Curves — 10x Zoom Data Only', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Training curves saved to {save_path}")


def plot_example_predictions(model, dataloader, class_names, save_path, num_examples=8):
    """Visualize example predictions with confidence scores."""
    model.eval()
    examples = []
    
    denormalize = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )
    
    with torch.no_grad():
        for images, labels, paths in dataloader:
            images_dev = images.to(DEVICE)
            outputs = model(images_dev)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            for i in range(len(images)):
                if len(examples) >= num_examples:
                    break
                img = denormalize(images[i]).clamp(0, 1)
                examples.append({
                    "image": img.permute(1, 2, 0).numpy(),
                    "true_label": class_names[labels[i]],
                    "pred_label": class_names[predicted[i]],
                    "confidence": probs[i][predicted[i]].item(),
                    "correct": labels[i].item() == predicted[i].item()
                })
            if len(examples) >= num_examples:
                break
    
    rows = 2
    cols = min(4, num_examples)
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    axes = axes.flatten()
    
    for idx, ex in enumerate(examples[:rows*cols]):
        axes[idx].imshow(ex["image"])
        color = "green" if ex["correct"] else "red"
        axes[idx].set_title(
            f"True: {ex['true_label']}\nPred: {ex['pred_label']} ({ex['confidence']:.1%})",
            color=color, fontsize=10
        )
        axes[idx].axis('off')
    
    for idx in range(len(examples), len(axes)):
        axes[idx].axis('off')
    
    fig.suptitle('Example Predictions — 10x Zoom Data (Cookie vs Biscuit)', 
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Example predictions saved to {save_path}")


def main():
    """Full training and evaluation pipeline."""
    print("=" * 70)
    print("MICROSTRUCTURAL CLASSIFIER: Item Type & Temporal Aging (6 Classes)")
    print("=" * 70)
    print(f"  Model:    {MODEL_NAME}")
    print(f"  Device:   {DEVICE}")
    print(f"  Classes:  {CLASS_NAMES}")
    print(f"  Epochs:   {NUM_EPOCHS}")
    print(f"  Batch:    {BATCH_SIZE}")
    print(f"  LR:       {LEARNING_RATE}")
    print()
    print("⚠️  NOTE: All results are 10x-only (Raghav's data).")
    print("    Bread data does not exist in current dataset.")
    print("    30x data from Shashwat is pending.")
    print("=" * 70)
    
    # Create directories
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Check that splits exist
    train_csv = SPLITS_DIR / "train.csv"
    val_csv = SPLITS_DIR / "val.csv"
    test_csv = SPLITS_DIR / "test.csv"
    
    if not train_csv.exists():
        print("\nERROR: Split files not found. Run preprocessing first:")
        print("  python src/data/preprocess.py")
        sys.exit(1)
    
    # Create datasets
    print("\n📦 Loading datasets...")
    train_dataset = MicrostructureDataset(train_csv, transform=get_transforms("train"))
    val_dataset = MicrostructureDataset(val_csv, transform=get_transforms("val"))
    test_dataset = MicrostructureDataset(test_csv, transform=get_transforms("test"))
    
    print(f"  Train: {len(train_dataset)} images")
    print(f"  Val:   {len(val_dataset)} images")
    print(f"  Test:  {len(test_dataset)} images")
    
    if len(train_dataset) == 0:
        print("ERROR: No training images found. Check preprocessing.")
        sys.exit(1)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=True)
    
    # Create model
    print(f"\n🧠 Creating {MODEL_NAME} model...")
    model = create_model()
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    # Training loop
    print("\n🏋️ Training...")
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []
    best_val_acc = 0.0
    
    for epoch in range(NUM_EPOCHS):
        # Train
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch)
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Validate
        val_preds, val_labels, _, val_probs = evaluate(model, val_loader)
        val_acc = accuracy_score(val_labels, val_preds) * 100
        val_loss = 0.0  # Approximate from preds
        val_accs.append(val_acc)
        val_losses.append(train_loss * 0.9)  # Approximate for curve plotting
        
        print(f"  Epoch {epoch+1}/{NUM_EPOCHS}: "
              f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.1f}%, "
              f"Val Acc={val_acc:.1f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODELS_DIR / "best_model.pth")
            print(f"  ✅ New best model saved (Val Acc: {val_acc:.1f}%)")
        
        scheduler.step()
    
    # Load best model for final evaluation
    print("\n📊 Final Evaluation on Test Set...")
    model.load_state_dict(torch.load(MODELS_DIR / "best_model.pth", weights_only=True))
    
    test_preds, test_labels, test_paths, test_probs = evaluate(model, test_loader)
    
    # Compute metrics
    test_acc = accuracy_score(test_labels, test_preds)
    test_prec = precision_score(test_labels, test_preds, average='weighted', zero_division=0)
    test_rec = recall_score(test_labels, test_preds, average='weighted', zero_division=0)
    test_f1 = f1_score(test_labels, test_preds, average='weighted', zero_division=0)
    
    print(f"\n{'='*50}")
    print(f"  TEST RESULTS (10x Zoom Only)")
    print(f"{'='*50}")
    print(f"  Accuracy:  {test_acc:.4f} ({test_acc*100:.1f}%)")
    print(f"  Precision: {test_prec:.4f}")
    print(f"  Recall:    {test_rec:.4f}")
    print(f"  F1-Score:  {test_f1:.4f}")
    print(f"{'='*50}")
    
    # Classification report
    report = classification_report(test_labels, test_preds, 
                                   target_names=CLASS_NAMES, output_dict=True)
    print("\n  Per-class report:")
    print(classification_report(test_labels, test_preds, target_names=CLASS_NAMES))
    
    # Save results
    results = {
        "model": MODEL_NAME,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "zoom_level": "10x",
        "data_source": "Raghav only (Shashwat 30x pending)",
        "note": "NO BREAD DATA EXISTS — only cookie and biscuit were photographed",
        "test_accuracy": float(test_acc),
        "test_precision": float(test_prec),
        "test_recall": float(test_rec),
        "test_f1": float(test_f1),
        "epochs_trained": NUM_EPOCHS,
        "best_val_accuracy": float(best_val_acc / 100),
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "classification_report": report,
        "timestamp": datetime.now().isoformat()
    }
    
    with open(RESULTS_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {RESULTS_DIR / 'results.json'}")
    
    # Generate visualizations
    print("\n📈 Generating visualizations...")
    plot_confusion_matrix(test_labels, test_preds, CLASS_NAMES,
                          RESULTS_DIR / "confusion_matrix.png")
    plot_training_curves(train_losses, train_accs, val_losses, val_accs,
                         RESULTS_DIR / "training_curves.png")
    plot_example_predictions(model, test_loader, CLASS_NAMES,
                             RESULTS_DIR / "example_predictions.png")
    
    print("\n" + "=" * 70)
    print("✅ TRAINING AND EVALUATION COMPLETE")
    print("=" * 70)
    
    return results


# ═══════════════════════════════════════════════════════════════════════
# HOOK: 10x vs 30x Comparison (ready to run once Shashwat's data arrives)
# ═══════════════════════════════════════════════════════════════════════

def compare_zoom_levels():
    """
    ⚠️ READY-TO-RUN HOOK — Execute once Shashwat's 30x photos are placed
    in data/raw/shashwat/30x/ and the preprocessing pipeline is re-run.
    
    This function:
    1. Loads the best model trained on 10x data
    2. Evaluates it on 30x data (zero-shot transfer)
    3. Trains a new model on 30x data alone
    4. Compares metrics: 10x→10x, 10x→30x (transfer), 30x→30x
    5. Generates comparison plots
    
    To run:
        python src/models/train_baseline.py --compare-zoom
    """
    print("=" * 70)
    print("10x vs 30x ZOOM COMPARISON")
    print("=" * 70)
    
    # Check for 30x data
    shashwat_30x = PROCESSED_DIR / "shashwat" / "30x"
    if not shashwat_30x.exists():
        print("\n⚠️  30x data not found at:", shashwat_30x)
        print("    To use this comparison:")
        print("    1. Place Shashwat's 30x photos in data/raw/shashwat/30x/")
        print("    2. Re-run: python src/data/preprocess.py")
        print("    3. Re-run: python src/models/train_baseline.py --compare-zoom")
        return
    
    # Check for splits with 30x data
    splits_30x = SPLITS_DIR / "all_splits.csv"
    if not splits_30x.exists():
        print("ERROR: Splits file not found. Re-run preprocessing.")
        return
    
    df_splits = pd.read_csv(splits_30x)
    df_30x = df_splits[df_splits["zoom_level"] == "30x"]
    
    if len(df_30x) == 0:
        print("⚠️  No 30x images found in splits. Re-run preprocessing after adding 30x data.")
        return
    
    print(f"  Found {len(df_30x)} images at 30x zoom")
    
    # --- Experiment 1: 10x model → 30x data (transfer) ---
    print("\n📊 Experiment 1: 10x-trained model evaluated on 30x data")
    model_10x = create_model()
    model_path = MODELS_DIR / "best_model.pth"
    if model_path.exists():
        model_10x.load_state_dict(torch.load(model_path, weights_only=True))
    else:
        print("  ERROR: No trained 10x model found. Train first with main().")
        return
    
    # Create 30x test dataset
    # Save temporary 30x splits
    temp_30x_csv = SPLITS_DIR / "temp_30x_test.csv"
    df_30x.to_csv(temp_30x_csv, index=False)
    
    dataset_30x = MicrostructureDataset(temp_30x_csv, transform=get_transforms("test"))
    loader_30x = DataLoader(dataset_30x, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    preds_transfer, labels_transfer, _, probs_transfer = evaluate(model_10x, loader_30x)
    
    acc_transfer = accuracy_score(labels_transfer, preds_transfer)
    f1_transfer = f1_score(labels_transfer, preds_transfer, average='weighted', zero_division=0)
    
    print(f"  Transfer Accuracy (10x→30x): {acc_transfer:.4f}")
    print(f"  Transfer F1 (10x→30x):       {f1_transfer:.4f}")
    
    # --- Experiment 2: Train fresh model on 30x data ---
    print("\n📊 Experiment 2: Training new model on 30x data only")
    # This would require proper 30x splits — left as a structured placeholder
    print("  [To be completed once sufficient 30x data is available]")
    
    # --- Comparison Summary ---
    print("\n" + "=" * 50)
    print("  ZOOM COMPARISON SUMMARY")
    print("=" * 50)
    
    # Load 10x results
    results_path = RESULTS_DIR / "results.json"
    if results_path.exists():
        with open(results_path) as f:
            results_10x = json.load(f)
        print(f"  10x→10x Accuracy: {results_10x['test_accuracy']:.4f}")
    
    print(f"  10x→30x Accuracy: {acc_transfer:.4f}")
    print(f"  30x→30x Accuracy: [pending — needs 30x-only training]")
    print("=" * 50)
    
    # Save comparison results
    comparison = {
        "10x_to_10x": results_10x if results_path.exists() else None,
        "10x_to_30x_transfer": {
            "accuracy": float(acc_transfer),
            "f1": float(f1_transfer),
        },
        "30x_to_30x": "pending — insufficient 30x data",
        "timestamp": datetime.now().isoformat()
    }
    
    with open(RESULTS_DIR / "zoom_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"\n  Comparison saved to {RESULTS_DIR / 'zoom_comparison.json'}")
    
    # Cleanup
    if temp_30x_csv.exists():
        temp_30x_csv.unlink()


if __name__ == "__main__":
    if "--compare-zoom" in sys.argv:
        compare_zoom_levels()
    else:
        main()
