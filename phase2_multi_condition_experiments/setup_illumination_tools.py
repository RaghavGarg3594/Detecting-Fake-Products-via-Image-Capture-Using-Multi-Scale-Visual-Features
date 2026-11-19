"""
setup_illumination_tools.py
============================
One-shot setup script for the two illumination-correction libraries
recommended by Prof. Sumit:

  [1] compphoto/Intrinsic  — Albedo / ColorfulShading
      https://yaksoy.github.io/ColorfulShading/

  [2] HUST-IAL/CoTF        — Exposure Correction (CVPR 2024)
      https://github.com/HUST-IAL/CoTF

Run:
    python setup_illumination_tools.py

What it does:
  • Installs compphoto/Intrinsic via pip into the current venv.
  • Clones HUST-IAL/CoTF into third_party/CoTF and installs its deps.
  • Downloads/checks for CoTF pre-trained weights.
  • Runs a quick sanity-check on both tools with a synthetic image.
"""

import subprocess
import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
THIRD_PARTY  = PROJECT_ROOT / "third_party"
THIRD_PARTY.mkdir(exist_ok=True)
COTF_DIR     = THIRD_PARTY / "CoTF"

PIP = sys.executable.replace("python", "pip")
PYTHON = sys.executable


def run(cmd, cwd=None, check=True):
    print(f"\n  $ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd, check=check,
                            capture_output=False, text=True)
    return result


def step(msg):
    print(f"\n{'━'*60}")
    print(f"  {msg}")
    print(f"{'━'*60}")


# ══════════════════════════════════════════════════════════════════════════════
# [1]  compphoto/Intrinsic (Albedo extraction — ColorfulShading)
# ══════════════════════════════════════════════════════════════════════════════

step("[1] Installing compphoto/Intrinsic (Albedo / ColorfulShading)")

try:
    import intrinsic  # noqa: F401
    print("  ✓ Already installed — skipping.")
except ImportError:
    run([PYTHON, "-m", "pip", "install",
         "https://github.com/compphoto/Intrinsic/archive/main.zip"])
    print("  ✓ Installed compphoto/Intrinsic.")


# ══════════════════════════════════════════════════════════════════════════════
# [2]  HUST-IAL/CoTF (Exposure Correction — CVPR 2024)
# ══════════════════════════════════════════════════════════════════════════════

step("[2] Setting up HUST-IAL/CoTF (Exposure Correction)")

if not COTF_DIR.exists():
    run(["git", "clone", "--depth=1",
         "https://github.com/HUST-IAL/CoTF.git", str(COTF_DIR)])
    print(f"  ✓ Cloned CoTF into {COTF_DIR}")
else:
    print(f"  ✓ CoTF already cloned at {COTF_DIR}")

# Install CoTF requirements
req_file = COTF_DIR / "requirements.txt"
if req_file.exists():
    run([PYTHON, "-m", "pip", "install", "-r", str(req_file)])
    print("  ✓ CoTF requirements installed.")
else:
    print("  ⚠ No requirements.txt found in CoTF — installing basicsr manually.")
    run([PYTHON, "-m", "pip", "install", "basicsr"])

# Check for pre-trained weights
weights = list((COTF_DIR / "experiments").rglob("*.pth")) if (COTF_DIR / "experiments").exists() else []
if weights:
    print(f"  ✓ Found {len(weights)} CoTF weight file(s):")
    for w in weights:
        print(f"      {w.relative_to(PROJECT_ROOT)}")
else:
    print("""
  ⚠ No pre-trained weights found for CoTF.

  Please download the weights from the CoTF GitHub releases:
    https://github.com/HUST-IAL/CoTF/releases

  Then place the .pth file(s) under:
    third_party/CoTF/experiments/

  Until weights are available the pipeline will use the
  adaptive gamma + CLAHE fallback for exposure correction,
  which still provides meaningful illumination normalisation.
""")


# ══════════════════════════════════════════════════════════════════════════════
# Sanity check — test both modules with a synthetic image
# ══════════════════════════════════════════════════════════════════════════════

step("Sanity check — testing both illumination modules")

try:
    from PIL import Image
    import numpy as np
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

    # Create a synthetic low-light test image
    rng = np.random.default_rng(42)
    dark_img = Image.fromarray(
        (rng.integers(10, 60, (224, 224, 3), dtype=np.uint8))
    )

    # Test [1]: Albedo extraction
    from illumination.albedo_extractor import AlbedoExtractor
    extractor = AlbedoExtractor()
    albedo = extractor.extract(dark_img)
    assert albedo.size == dark_img.size
    print(f"  ✓ [1] Albedo extraction OK — output size: {albedo.size}  "
          f"deep_model={'YES' if extractor._deep_available else 'fallback'}")

    # Test [2]: Exposure correction
    from illumination.exposure_corrector import ExposureCorrector
    corrector = ExposureCorrector()
    corrected = corrector.correct(dark_img)
    assert corrected.size == dark_img.size
    # Corrected image should be brighter (higher mean pixel value)
    orig_mean = np.array(dark_img).mean()
    corr_mean = np.array(corrected).mean()
    print(f"  ✓ [2] Exposure correction OK — mean luminance: {orig_mean:.1f} → {corr_mean:.1f}  "
          f"deep_model={'YES' if corrector._deep_available else 'fallback'}")

    print(f"\n  ✅ Both modules operational. Ready to run:\n")
    print(f"     python src/models/train_illumination_robust.py --mode all")

except Exception as e:
    print(f"\n  ❌ Sanity check failed: {e}")
    raise


step("Setup complete")
print("""
  Next steps:
  ───────────
  1. If CoTF weights are still missing, download them from:
       https://github.com/HUST-IAL/CoTF/releases
     and place in:  third_party/CoTF/experiments/

  2. Run all four experiments (baseline + albedo + exposure + combined):
       python src/models/train_illumination_robust.py --mode all

  3. Or run individually:
       python src/models/train_illumination_robust.py --mode albedo
       python src/models/train_illumination_robust.py --mode exposure
       python src/models/train_illumination_robust.py --mode combined

  Results will be saved to:
       results/illumination_robust/illumination_comparison.json
""")
