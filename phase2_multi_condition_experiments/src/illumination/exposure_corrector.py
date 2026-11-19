"""
Exposure Corrector — Wrapper for HUST-IAL/CoTF
===============================================
Reference: https://github.com/HUST-IAL/CoTF
Paper: "Real-Time Exposure Correction via Collaborative Transformations
        and Adaptive Sampling" (CVPR 2024)

Usage:
    corrector = ExposureCorrector()
    corrected_img = corrector.correct(pil_image)         # returns PIL.Image (RGB)
    corrected_arr = corrector.correct_numpy(pil_image)   # returns float32 np array [0,1]

The corrector fixes both under-exposure (low-light / dark photos) and
over-exposure (harsh sunlight / high-light), bringing the image into a
"normal" exposure range before the classifier sees it.

Setup (run once):
    git clone https://github.com/HUST-IAL/CoTF.git  third_party/CoTF
    cd third_party/CoTF && pip install -r requirements.txt
    # Then download pre-trained weights into third_party/CoTF/experiments/
    # (see README at https://github.com/HUST-IAL/CoTF)

Fallback (no CoTF installation):
    Uses a lightweight histogram-equalisation + gamma-correction approach
    that handles both under- and over-exposure without any extra install.
"""

import sys
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Path where CoTF is cloned (relative to this file → project root)
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
_COTF_DIR = _PROJECT_ROOT / "third_party" / "CoTF"

_COTF_AVAILABLE = None   # None = not yet checked
_COTF_MODEL = None       # Lazy-loaded network


def _setup_basicsr_mock():
    """Mock basicsr registry and utils so CoTF can import without legacy basicsr package."""
    import types
    import torch.nn as nn
    if "basicsr" not in sys.modules:
        basicsr = types.ModuleType("basicsr")
        sys.modules["basicsr"] = basicsr

        basicsr_utils = types.ModuleType("basicsr.utils")
        basicsr_utils.scandir = lambda *args, **kwargs: []
        basicsr_utils.get_root_logger = lambda *args, **kwargs: None
        sys.modules["basicsr.utils"] = basicsr_utils

        basicsr_reg = types.ModuleType("basicsr.utils.registry")
        class DummyRegistry:
            @staticmethod
            def register():
                def dec(cls): return cls
                return dec
        basicsr_reg.ARCH_REGISTRY = DummyRegistry()
        sys.modules["basicsr.utils.registry"] = basicsr_reg

        basicsr_ops = types.ModuleType("basicsr.ops")
        sys.modules["basicsr.ops"] = basicsr_ops
        basicsr_dcn = types.ModuleType("basicsr.ops.dcn")
        basicsr_dcn.ModulatedDeformConvPack = nn.Module
        basicsr_dcn.modulated_deform_conv = None
        sys.modules["basicsr.ops.dcn"] = basicsr_dcn


def _check_cotf_available() -> bool:
    global _COTF_AVAILABLE
    if _COTF_AVAILABLE is None:
        try:
            if not _COTF_DIR.exists():
                raise FileNotFoundError(f"CoTF directory not found: {_COTF_DIR}")
            _setup_basicsr_mock()
            if str(_COTF_DIR) not in sys.path:
                sys.path.insert(0, str(_COTF_DIR))
            from archs.co_lut_arch import CoNet  # noqa: F401
            _COTF_AVAILABLE = True
            logger.info("CoTF (CoNet) successfully initialized.")
        except Exception as e:
            _COTF_AVAILABLE = False
            logger.warning(
                f"CoTF not available ({e}). Using histogram-equalisation fallback."
            )
    return _COTF_AVAILABLE


def _load_cotf_model(weight_path: Optional[Path] = None):
    """Load CoTF CoNet model and weights (once per process)."""
    global _COTF_MODEL
    if _COTF_MODEL is not None:
        return _COTF_MODEL

    import torch
    _setup_basicsr_mock()
    if str(_COTF_DIR) not in sys.path:
        sys.path.insert(0, str(_COTF_DIR))
    from archs.co_lut_arch import CoNet

    if weight_path is None:
        # Prefer sice_net.pth or lcdp_net.pth or msec_net.pth
        for name in ["sice_net.pth", "lcdp_net.pth", "msec_net.pth"]:
            cand = _COTF_DIR / "experiments" / name
            if cand.exists():
                weight_path = cand
                break
        if weight_path is None:
            candidates = list((_COTF_DIR / "experiments").rglob("*.pth"))
            if not candidates:
                raise FileNotFoundError("No .pth weights found in third_party/CoTF/experiments/")
            weight_path = candidates[0]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CoNet().to(device)
    state = torch.load(str(weight_path), map_location=device, weights_only=False)
    state_dict = state.get("params", state.get("state_dict", state))
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    _COTF_MODEL = model
    logger.info(f"CoTF CoNet loaded with {weight_path.name} on {device}.")
    return _COTF_MODEL


# ── Fallback: Adaptive Gamma + CLAHE ─────────────────────────────────────────

def _adaptive_exposure_correction(pil_img: Image.Image) -> Image.Image:
    """
    Heuristic exposure correction without deep model.

    1. Estimate mean luminance of the image.
    2. If under-exposed (dark): apply gamma < 1 to brighten.
    3. If over-exposed (bright): apply gamma > 1 to darken.
    4. Apply CLAHE on L-channel for local contrast normalisation.

    This is a reasonable signal to the classifier about the true surface
    appearance, though not as powerful as the learned CoTF model.
    """
    import cv2

    img_np = np.array(pil_img.convert("RGB"))
    # ── Step 1: luminance-based gamma ──────────────────────────────────────
    mean_lum = img_np.mean() / 255.0
    target_lum = 0.45  # middle-grey target
    if mean_lum > 1e-6:
        gamma = np.log(target_lum) / np.log(mean_lum)
        gamma = float(np.clip(gamma, 0.4, 2.5))   # safety clamp
    else:
        gamma = 1.0

    lut = np.array([min(255, int(255 * (i / 255.0) ** gamma))
                    for i in range(256)], dtype=np.uint8)
    img_gamma = lut[img_np]

    # ── Step 2: CLAHE on L-channel for local normalisation ─────────────────
    lab = cv2.cvtColor(img_gamma, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    lab_eq = cv2.merge([l_eq, a_chan, b_chan])
    result = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)
    return Image.fromarray(result)


# ── Public API ────────────────────────────────────────────────────────────────

class ExposureCorrector:
    """
    Correct image exposure (under- or over-exposed) before feeding to the
    biscuit-age classifier.

    Parameters
    ----------
    use_fallback : bool
        If True, always use the gamma+CLAHE heuristic (no installation needed).
        If False (default), try the learned CoTF model first.
    weight_path : Path or None
        Explicit path to CoTF .pth weights; auto-discovered if None.
    """

    def __init__(self, use_fallback: bool = False, weight_path: Optional[Path] = None):
        self.use_fallback = use_fallback
        self.weight_path = weight_path
        self._deep_available = False
        if not use_fallback:
            self._deep_available = _check_cotf_available()

    def _correct_deep(self, pil_img: Image.Image) -> np.ndarray:
        """Run CoTF inference and return float32 [0, 1] corrected image."""
        import torch

        model = _load_cotf_model(self.weight_path)
        device = next(model.parameters()).device

        # Prepare input tensor: (1, 3, H, W) in [0, 1]
        img_np = np.array(pil_img.convert("RGB")).astype(np.float32) / 255.0
        tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(tensor)   # (1, 3, H, W)

        result = out.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        result = np.clip(result, 0.0, 1.0).astype(np.float32)
        return result

    def correct_numpy(self, pil_img: Image.Image) -> np.ndarray:
        """
        Correct exposure and return float32 numpy array [0, 1], shape (H, W, 3).
        """
        if self._deep_available and not self.use_fallback:
            try:
                return self._correct_deep(pil_img)
            except Exception as e:
                logger.warning(f"CoTF inference failed ({e}); using fallback.")

        pil_result = _adaptive_exposure_correction(pil_img)
        return np.array(pil_result).astype(np.float32) / 255.0

    def correct(self, pil_img: Image.Image) -> Image.Image:
        """
        Correct exposure and return as uint8 PIL Image (RGB).
        """
        arr = self.correct_numpy(pil_img)
        arr_uint8 = (arr * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr_uint8, mode="RGB")


# ── Convenience transform ─────────────────────────────────────────────────────

class ExposureCorrectionTransform:
    """
    A callable insertable into a torchvision Compose() pipeline that
    applies exposure correction before Resize/ToTensor/Normalize.

    Example
    -------
    transforms.Compose([
        ExposureCorrectionTransform(),   # <--- insert here
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(...),
    ])
    """

    def __init__(self, use_fallback: bool = False, weight_path: Optional[Path] = None):
        self._corrector = ExposureCorrector(use_fallback=use_fallback, weight_path=weight_path)

    def __call__(self, pil_img: Image.Image) -> Image.Image:
        return self._corrector.correct(pil_img)

    def __repr__(self):
        return f"ExposureCorrectionTransform(deep={self._corrector._deep_available})"
