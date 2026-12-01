"""Local web app: Real vs Fake detection for Adidas and Jockey socks from ordinary phone photographs.

Run (from the repository root):
    streamlit run phase5_web_app/app.py        ->  http://localhost:8501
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
def sample_images(brand: str):
    """Sample photographs shipped with the repository: data/samples/<brand>/<label>_<zoom>.jpg"""
    recs = []
    for p in sorted((ROOT / "data" / "samples" / brand).glob("*.jpg")):
        label, zoom = p.stem.split("_")
        recs.append({"cache": str(p.relative_to(ROOT)), "label": label, "zoom": zoom})
    return recs


PER_CLASS = json.load(open(ROOT / "results" / "report_numbers" / "final_per_class.json"))
_A10 = json.load(open(ROOT / "results" / "report_numbers" / "adidas_10x.json"))
PER_CLASS["adidas"]["10x"] = {lab: {"acc": _A10["accuracy"][lab], "n": _A10["photos"][lab]} for lab in ("real", "fake")}

# Zoom levels offered in the app. Adidas photographs taken at 10x are analysed with the 5x Adidas classifier.
EXTRA_ZOOMS = {"adidas": {"10x": "5x"}}


def zoom_options(brand: str, model_zooms) -> list[str]:
    return list(model_zooms) + list(EXTRA_ZOOMS.get(brand, {}))


def model_zoom(brand: str, z: str) -> str:
    return EXTRA_ZOOMS.get(brand, {}).get(z, z)


def pct(brand: str, z: str, v: float) -> str:
    return f"{v:.2%}" if (brand, z) == ("adidas", "10x") else f"{v:.1%}"


st.title("Real vs Fake product detector")
st.caption("Ordinary smartphone photographs analysed with multi-scale DINOv2 features. "
           "Minor project - Raghav Garg & Shashwat Rajan (advisor: Sumit Shekhar).")

with st.sidebar:
    st.header("Settings")
    brand_label = st.radio("Product", list(BRANDS))
    brand = BRANDS[brand_label]
    model = get_model(brand)
    zoom = st.selectbox("Zoom level used for the photo(s)", zoom_options(brand, model.meta["zooms"]))
    st.divider()
    m = model.meta
    st.subheader("Model card")
    st.markdown(f"- Encoders: **{' + '.join(e.upper().replace('DINOV2_', 'DINOv2-') for e in m['encoders'])}** "
                f"(frozen, averaged)\n"
                f"- Input: grayscale-normalised; view: global + local multi-scale crops (23 per photo)\n"
                f"- Feature standardisation per camera and zoom level\n"
                f"- Phone calibration is automatic (from the photo's EXIF data)\n\n"
                f"**Accuracy of detecting real and fake {brand_label}**\n\n"
                + "".join(f"- {z} zoom: Real **{pct(brand, z, PER_CLASS[brand][z]['real']['acc'])}**, "
                          f"Fake **{pct(brand, z, PER_CLASS[brand][z]['fake']['acc'])}**\n"
                          for z in zoom_options(brand, m["zooms"])))
    st.caption(f"Tip: with a new phone, upload {AUTO_BATCH_MIN} or more photos (a mix of items) at once for the best result.")

tab_up, tab_demo = st.tabs(["Upload photos", "Try sample photos"])


def show_results(images, names, truths=None):
    with st.spinner("Analysing (23 crops per photo)..."):
        p, how = model.predict_auto(images, zoom=model_zoom(brand, zoom))
    cols = st.columns(min(3, len(images)))
    for i, (im, nm, pf, hw) in enumerate(zip(images, names, p, how)):
        with cols[i % len(cols)]:
            st.image(im, width="stretch", caption=nm)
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
        shown = []
        for z in model.meta["zooms"]:
            rz = [r for r in recs if r["zoom"] == z]
            if rz:
                ims = [Image.open(ROOT / r["cache"]) for r in rz]
                shown += zip(ims, rz, [float(x) for x in model.predict_auto(ims, zoom=z)[0]])
        cols = st.columns(max(4, len(shown)))
        for c, (im, r, pf) in zip(cols, shown):
            with c:
                st.markdown(f"**{r['zoom']} zoom**")
                st.image(im, width=220, caption=f"True label: {r['label'].upper()}")
                v = "FAKE" if pf >= 0.5 else "REAL"
                st.markdown(f"**Prediction: {v}**  \nP(fake) = {pf:.3f} - "
                            f"{'correct' if v.lower() == r['label'] else 'WRONG'}")
