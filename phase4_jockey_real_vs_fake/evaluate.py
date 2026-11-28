"""Final real-vs-fake evaluation for Jockey (see README.md in this folder).

    python phase4_jockey_real_vs_fake/evaluate.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root
from src.fakeprod.evaluate_final import main  # noqa: E402

if __name__ == "__main__":
    main("jockey")
