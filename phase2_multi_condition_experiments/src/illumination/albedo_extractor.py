"""
Albedo Extractor — Wrapper for compphoto/Intrinsic (ColorfulShading / Ordinal Shading)
=======================================================================================
Reference: https://yaksoy.github.io/ColorfulShading/
Repo:      https://github.com/compphoto/Intrinsic

Usage:
    extractor = AlbedoExtractor()
    albedo_img = extractor.extract(pil_image)         # returns PIL.Image (RGB)
    albedo_arr = extractor.extract_numpy(pil_image)   # returns float32 np array [0,1]

The albedo layer removes illumination / shading, leaving only the
intrinsic surface colour — this helps our model ignore lighting
variations (low-light vs high-light) at both train and inference time.

Installation (run once):
    pip install https://github.com/compphoto/Intrinsic/archive/main.zip
"""

import numpy as np
from PIL import Image
import logging

logger = logging.getLogger(__name__)

# Lazy-loaded globals so the heavy model only loads once per process
_INTRINSIC_MODELS = None
_INTRINSIC_AVAILABLE = None


def _check_intrinsic_available():
    """Return True if the compphoto/Intrinsic package is importable."""
    global _INTRINSIC_AVAILABLE
    if _INTRINSIC_AVAILABLE is None:
        try:
            import intrinsic  # noqa: F401
            import chrislib  # noqa: F401
            _INTRINSIC_AVAILABLE = True
        except ImportError:
            _INTRINSIC_AVAILABLE = False
            logger.warning(
                "compphoto/Intrinsic not installed. "
                "Run:  pip install https://github.com/compphoto/Intrinsic/archive/main.zip\n"
                "Falling back to CLAHE-based albedo approximation."
            )
    return _INTRINSIC_AVAILABLE


def _load_intrinsic_models():
    """Load the Intrinsic decomposition models (once per process)."""
    global _INTRINSIC_MODELS
    if _INTRINSIC_MODELS is None:
        from intrinsic.pipeline import load_models
        logger.info("Loading Intrinsic (ColorfulShading) models …")
        _INTRINSIC_MODELS = load_models("v2")
        logger.info("Intrinsic models loaded.")
    return _INTRINSIC_MODELS


# ── Fallback: CLAHE-based albedo approximation ────────────────────────────────

def _clahe_albedo_approx(pil_img: Image.Image) -> Image.Image:
    """
    Lightweight albedo approximation when the deep model is unavailable.

    Strategy:
      1. Convert to LAB colour space.
      2. Apply CLAHE to the L (luminance) channel — normalises global exposure
         and suppresses extreme shadows / highlights.
      3. Reconstruct and return as RGB PIL image.

    This is NOT a true intrinsic decomposition but meaningfully reduces
    illumination variance for classification.
    """
    import cv2
    img_np = np.array(pil_img.convert("RGB"))
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    lab_eq = cv2.merge([l_eq, a_chan, b_chan])
    rgb_eq = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb_eq)


# ── Public API ────────────────────────────────────────────────────────────────

class AlbedoExtractor:
    """
    Extract the albedo (intrinsic reflectance) layer from an image to
    decouple surface appearance from lighting conditions.

    Parameters
    ----------
    use_fallback : bool
        If True, always use the CLAHE fallback (faster, no extra install).
        If False (default), try the deep model first, fall back if unavailable.
    """

    def __init__(self, use_fallback: bool = False):
        self.use_fallback = use_fallback
        self._deep_available = False
        if not use_fallback:
            self._deep_available = _check_intrinsic_available()

    def _extract_deep(self, pil_img: Image.Image) -> np.ndarray:
        """Run the Intrinsic pipeline (stage=3) and return albedo as float32 [0,1]."""
        import cv2
        from intrinsic.pipeline import run_pipeline

        models = _load_intrinsic_models()

        w_orig, h_orig = pil_img.size
        img_np = np.array(pil_img.convert("RGB")).astype(np.float32) / 255.0
        # stage=3 generates hr_alb in <1s on GPU, bypassing the slow diffusion stage 4
        result = run_pipeline(models, img_np, stage=3, base_size=256, device="cuda")

        # 'hr_alb' (high-res diffuse albedo)
        if "hr_alb" in result:
            albedo = result["hr_alb"].astype(np.float32)
        elif "albedo" in result:
            albedo = result["albedo"].astype(np.float32)
        else:
            albedo = result.get("lr_alb", img_np).astype(np.float32)

        albedo = np.clip(albedo, 0.0, 1.0)
        if (albedo.shape[1], albedo.shape[0]) != (w_orig, h_orig):
            albedo = cv2.resize(albedo, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
        return albedo

    def extract_numpy(self, pil_img: Image.Image) -> np.ndarray:
        """
        Extract albedo as a float32 numpy array in range [0, 1], shape (H, W, 3).
        """
        if self._deep_available and not self.use_fallback:
            try:
                return self._extract_deep(pil_img)
            except Exception as e:
                logger.warning(f"Deep albedo extraction failed ({e}); using fallback.")

        # Fallback: CLAHE normalisation
        result_pil = _clahe_albedo_approx(pil_img)
        return np.array(result_pil).astype(np.float32) / 255.0

    def extract(self, pil_img: Image.Image) -> Image.Image:
        """
        Extract albedo and return as a uint8 PIL Image (RGB).
        """
        arr = self.extract_numpy(pil_img)  # float32 [0,1]
        arr_uint8 = (arr * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr_uint8, mode="RGB")


# ── Convenience transform for use inside torchvision pipelines ────────────────

class AlbedoTransform:
    """
    A callable that can be inserted into a torchvision Compose() pipeline.
    It converts a PIL Image → albedo PIL Image before the standard
    Resize/ToTensor/Normalize transforms run.

    Example
    -------
    transforms.Compose([
        AlbedoTransform(),           # <--- insert here
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(...),
    ])
    """

    def __init__(self, use_fallback: bool = False):
        # Build once, shared across all calls (lazy model load)
        self._extractor = AlbedoExtractor(use_fallback=use_fallback)

    def __call__(self, pil_img: Image.Image) -> Image.Image:
        return self._extractor.extract(pil_img)

    def __repr__(self):
        return f"AlbedoTransform(deep={self._extractor._deep_available})"
