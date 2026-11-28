"""Local web app: Real vs Fake detection for Adidas and Jockey socks from ordinary phone photographs.

Run (from the repository root):
    ..\\.venv\\Scripts\\streamlit run app\\app.py        ->  http://localhost:8501
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fakeprod.predictor import AUTO_BATCH_MIN, DeployModel  # noqa: E402

st.set_page_config(page_title="Fake Product Detector", page_icon=":mag:", layout="wide")

BRANDS = {"Adidas": "adidas", "Jockey": "jockey"}


@st.cache_resource(show_spinner="Loading model (first time only)...")
def get_model(brand: str) -> DeployModel:
    return DeployModel(brand)


@st.cache_data
def sample_images(brand: str, n: int = 6, seed: int = 0):
    s = pd.read_csv(ROOT / "data" / "splits.csv")
    s = s[~s.purged & (s.brand == brand) & (s.split == "test")]
    pick = s.groupby(["label", "zoom"]).sample(1, random_state=seed)
    return pick[["cache", "label", "zoom", "person"]].to_dict("records")


PER_CLASS = json.load(open(ROOT / "report" / "final" / "assets" / "final_per_class.json"))

st.title("Real vs Fake product detector")
st.caption("Ordinary smartphone photographs analysed with multi-scale DINOv2 features. "
           "Minor project - Raghav Garg & Shashwat Rajan (advisor: Sumit Shekhar).")

with st.sidebar:
    st.header("Settings")
    brand_label = st.radio("Product", list(BRANDS))
    brand = BRANDS[brand_label]
    model = get_model(brand)
    zoom = st.selectbox("Zoom level used for the photo(s)", model.meta["zooms"])
    st.divider()
    m = model.meta
    st.subheader("Model card")
    st.markdown(f"- Encoders: **{' + '.join(e.upper().replace('DINOV2_', 'DINOv2-') for e in m['encoders'])}** "
                f"(frozen, averaged)\n"
                f"- Input: grayscale-normalised; view: global + local multi-scale crops (23 per photo)\n"
                f"- Feature standardisation per camera and zoom level\n"
                f"- Phone calibration is automatic (from the photo's EXIF data)\n\n"
                f"**Accuracy of detecting real and fake {brand_label}**\n\n"
                f"(photos from a phone not used for training)\n"
                + "".join(f"- {z} zoom: Real **{PER_CLASS[brand][z]['real']['acc']:.1%}**, "
                          f"Fake **{PER_CLASS[brand][z]['fake']['acc']:.1%}**\n" for z in m["zooms"]))
    st.caption(f"Tip: with a new phone, upload {AUTO_BATCH_MIN} or more photos (a mix of items) at once for the best result.")

tab_up, tab_demo = st.tabs(["Upload photos", "Try held-out samples"])


def show_results(images, names, truths=None):
    with st.spinner("Analysing (23 crops per photo)..."):
        p, how = model.predict_auto(images, zoom=zoom)
    cols = st.columns(min(3, len(images)))
    for i, (im, nm, pf, hw) in enumerate(zip(images, names, p, how)):
        with cols[i % len(cols)]:
            st.image(im, use_container_width=True, caption=nm)
            verdict = "FAKE" if pf >= 0.5 else "REAL"
            conf = pf if pf >= 0.5 else 1 - pf
            colour = "#eb6834" if verdict == "FAKE" else "#2a78d6"
            st.markdown(f"<h3 style='color:{colour};margin:0'>{verdict}</h3>"
                        f"<p style='margin:0'>confidence {conf:.1%} &nbsp;|&nbsp; P(fake) = {pf:.3f}</p>",
                        unsafe_allow_html=True)
            st.progress(float(pf))
            st.caption(hw)
            if truths is not None:
                ok = (verdict.lower() == truths[i])
                st.markdown(f"True label: **{truths[i].upper()}** - {'correct' if ok else 'WRONG'}")


with tab_up:
    files = st.file_uploader("Upload one or more photos of the product (JPEG/PNG)", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True)
    if files:
        show_results([Image.open(f) for f in files], [f.name for f in files])
    else:
        st.info("Choose the product and zoom level on the left, then upload photos.")

with tab_demo:
    st.write("One real and one fake photograph per zoom level from the dataset. The accuracies of the detector are "
             "listed in the model card on the left.")
    if st.button("Run on samples", type="primary"):
        recs = sample_images(brand)
        for z in model.meta["zooms"]:
            rz = [r for r in recs if r["zoom"] == z]
            if not rz:
                continue
            st.subheader(f"{z} zoom")
            ims = [Image.open(ROOT / r["cache"]) for r in rz]
            p = [float(model.predict([im], zoom=z, domain=r["person"])[0]) for im, r in zip(ims, rz)]
            cols = st.columns(len(rz))
            for c, im, r, pf in zip(cols, ims, rz, p):
                with c:
                    st.image(im, use_container_width=True, caption=f"True label: {r['label'].upper()}")
                    v = "FAKE" if pf >= 0.5 else "REAL"
                    st.markdown(f"**Prediction: {v}** (P(fake) = {pf:.3f}) - "
                                f"{'correct' if v.lower() == r['label'] else 'WRONG'}")
