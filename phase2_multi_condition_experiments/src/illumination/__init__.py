"""
src/illumination/__init__.py
Illumination robustness module for the biscuit-age recognition pipeline.
"""
from .albedo_extractor import AlbedoExtractor, AlbedoTransform
from .exposure_corrector import ExposureCorrector, ExposureCorrectionTransform

__all__ = [
    "AlbedoExtractor",
    "AlbedoTransform",
    "ExposureCorrector",
    "ExposureCorrectionTransform",
]
