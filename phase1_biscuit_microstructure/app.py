import os
import sys
import torch
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from pathlib import Path
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import timm

# ──── Configuration ────
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
V2_MODELS_DIR = MODELS_DIR / "v2"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Updated to 3-class scheme (FINAL labeling)
NUM_CLASSES = 3
CLASS_NAMES = ["new", "mid", "old"]
CLASS_DISPLAY = {
    "new": ("🟢 New", "Day 1-2", "#00C853"),
    "mid": ("🟡 Mid", "Day 3-4", "#FFB300"),
    "old": ("🔴 Old", "Day 5-7", "#FF4B4B"),
}

# Model name to timm name mapping
TIMM_NAMES = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "efficientnet_b3": "efficientnet_b3",
    "efficientnet_b4": "efficientnet_b4",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "swin_base_384": "swin_base_patch4_window12_384",
    "vit_b16": "vit_base_patch16_224",
}

# Setup page config
st.set_page_config(
    page_title="Microstructure Classifier",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium styling
st.markdown("""
<style>
    .main {
        background-color: #0E1117;
    }
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #171b24 100%);
    }
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
        color: #F0F2F6;
    }
    .prediction-box {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        text-align: center;
        margin-top: 20px;
    }
    .confidence-bar {
        height: 10px;
        border-radius: 5px;
        background: linear-gradient(90deg, #FF4B4B 0%, #00C853 100%);
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)


def find_best_model():
    """Find the best v2 model checkpoint, falling back to v1 if needed."""
    if V2_MODELS_DIR.exists():
        best_ckpts = sorted(V2_MODELS_DIR.glob("*_best.pth"))
        if best_ckpts:
            best_path = None
            best_acc = 0
            for ckpt_path in best_ckpts:
                try:
                    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    acc = ckpt.get("val_acc", 0)
                    if acc > best_acc:
                        best_acc = acc
                        best_path = ckpt_path
                except Exception:
                    continue
            if best_path:
                return best_path

    old_model = MODELS_DIR / "best_model.pth"
    if old_model.exists():
        return old_model
    return None


@st.cache_resource
def load_model():
    """Load the best available model (v2 preferred, v1 fallback)."""
    try:
        model_path = find_best_model()
        if model_path is None:
            return None, None, None

        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=True)

        if "model_name" in checkpoint:
            model_name = checkpoint["model_name"]
            image_size = checkpoint.get("image_size", 224)
            num_classes = checkpoint.get("num_classes", NUM_CLASSES)
            timm_name = TIMM_NAMES.get(model_name, model_name)

            try:
                model = timm.create_model(timm_name, pretrained=False,
                                          num_classes=num_classes, img_size=image_size)
            except TypeError:
                model = timm.create_model(timm_name, pretrained=False,
                                          num_classes=num_classes)

            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(DEVICE)
            model.eval()
            return model, model_name, image_size
        else:
            model = timm.create_model("resnet50", pretrained=False, num_classes=6)
            model.load_state_dict(checkpoint)
            model.to(DEVICE)
            model.eval()
            return model, "resnet50", 224

    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None


def get_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


def get_gradcam_target_layer(model, model_name):
    """Get the appropriate target layer for Grad-CAM based on architecture."""
    try:
        if model_name.startswith("resnet"):
            return [model.layer4[-1]]
        elif model_name.startswith("efficientnet"):
            return [model.bn2]
        elif model_name.startswith("convnext"):
            return [model.stages[-1]]
        elif model_name.startswith("swin"):
            return [model.layers[-1]]
        elif model_name.startswith("vit"):
            return [model.blocks[-1].norm1]
        else:
            return [model.layer4[-1]]
    except Exception:
        return None


def generate_prediction_and_cam(model, model_name, img, image_size=224):
    """Generate prediction and Grad-CAM overlay."""
    transform = get_transform(image_size)
    input_tensor = transform(img).unsqueeze(0).to(DEVICE)

    rgb_img = np.array(img.resize((image_size, image_size))) / 255.0

    target_layers = get_gradcam_target_layer(model, model_name)

    cam_image = None
    if target_layers:
        try:
            cam = GradCAM(model=model, target_layers=target_layers)
            grayscale_cam = cam(input_tensor=input_tensor, targets=None)
            grayscale_cam = grayscale_cam[0, :]
            cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
        except Exception as e:
            st.warning(f"Grad-CAM not available for {model_name}: {e}")

    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.softmax(output, dim=1)

        n_classes = output.shape[1]
        class_names = CLASS_NAMES if n_classes == 3 else [
            "biscuit_fresh", "biscuit_mid", "biscuit_old",
            "cookie_fresh", "cookie_mid", "cookie_old"
        ]

        all_probs = {class_names[i]: prob[0, i].item() for i in range(n_classes)}

        pred_idx = output.argmax(dim=1).item()
        pred_class = class_names[pred_idx]
        pred_prob = prob[0, pred_idx].item()

    return pred_class, pred_prob, cam_image, all_probs


def main():
    st.title("🔍 Microstructural Timeline Classifier")
    st.markdown("""
    Upload a high-zoom macro photograph to classify its freshness stage
    and visualize the micro-structural features the model uses for its decision.
    """)

    model, model_name, image_size = load_model()

    if model is None:
        st.warning("⚠️ Model weights not found. Please run the training script first.")
        return

    is_v2 = (model_name is not None and "model_name" != "resnet50_v1")
    n_classes = NUM_CLASSES if is_v2 else 6

    # Sidebar
    st.sidebar.header("Control Panel")
    st.sidebar.markdown("---")

    sidebar_info = (
        f"**Project:** Timeline-Based Change Detection\n\n"
        f"**Model:** {model_name or 'ResNet-50'}\n\n"
        f"**Resolution:** {image_size or 224}×{image_size or 224}\n\n"
        f"**Classes:** {n_classes} ({'new / mid / old' if n_classes == 3 else '6-class'})"
    )
    st.sidebar.info(sidebar_info)

    if n_classes == 3:
        st.sidebar.markdown("### Class Definitions")
        st.sidebar.markdown(
            "- 🟢 **New**: Day 1-2 (fresh)\n"
            "- 🟡 **Mid**: Day 3-4 (moderate)\n"
            "- 🔴 **Old**: Day 5-7 (aged)"
        )

    uploaded_file = st.file_uploader("Upload Macro Image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Macro Image")
                st.image(image, use_container_width=True)

            with st.spinner("Analyzing Microstructure & Generating Grad-CAM..."):
                pred_class, pred_prob, cam_image, all_probs = generate_prediction_and_cam(
                    model, model_name, image, image_size
                )

            with col2:
                st.subheader("Grad-CAM Activation Map")
                if cam_image is not None:
                    st.image(cam_image, use_container_width=True)
                else:
                    st.info("Grad-CAM not available for this model architecture.")

            # Display prediction
            if n_classes == 3:
                display_name, day_range, color = CLASS_DISPLAY.get(
                    pred_class, ("Unknown", "", "#888")
                )
                st.markdown(f"""
                <div class="prediction-box">
                    <h2>Freshness Stage: <span style="color: {color};">{display_name}</span></h2>
                    <p style="font-size: 1.1rem; color: #aaa;">{day_range}</p>
                    <p style="font-size: 1.2rem; margin-bottom: 5px;">Confidence: {pred_prob:.2%}</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                item_pred, age_pred = pred_class.split('_')
                st.markdown(f"""
                <div class="prediction-box">
                    <h2>Item: <span style="color: #3498db;">{item_pred.capitalize()}</span></h2>
                    <h2>Age: <span style="color: {'#00C853' if pred_prob > 0.8 else '#FFB300'};">{age_pred.capitalize()}</span></h2>
                    <p style="font-size: 1.2rem;">Confidence: {pred_prob:.2%}</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br><hr><br>", unsafe_allow_html=True)
            st.subheader("Probability Breakdown (All Classes)")

            sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)

            for class_name, p in sorted_probs:
                if n_classes == 3:
                    disp, _, clr = CLASS_DISPLAY.get(class_name, (class_name, "", "#3498db"))
                    display_label = disp
                    color = clr if p == pred_prob else "#3498db"
                else:
                    item_name, age_name = class_name.split('_')
                    display_label = f"{item_name.capitalize()} ({age_name.capitalize()})"
                    color = "#00C853" if p == pred_prob else "#3498db"

                st.markdown(f"""
                <div style="margin-bottom: 12px;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px; font-family: 'Inter', sans-serif; color: #F0F2F6;">
                        <span style="font-weight: {'bold' if p == pred_prob else 'normal'};">{display_label}</span>
                        <span style="font-weight: {'bold' if p == pred_prob else 'normal'};">{p:.1%}</span>
                    </div>
                    <div style="height: 8px; background: rgba(255,255,255,0.1); border-radius: 4px; overflow: hidden;">
                        <div style="width: {p*100}%; height: 100%; background: {color}; border-radius: 4px;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error processing image: {e}")

if __name__ == "__main__":
    main()

