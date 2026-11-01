"""
Ophthalmology Clinical Tasks Package
====================================
"""

from .glaucoma_cdr import GlaucomaCDRPipeline
from .dr_grading import DiabeticRetinopathyPipeline
from .amd_detection import AMDDetectionPipeline
from .cataract_screening import CataractScreeningPipeline
from .vessel_segmentation import VesselSegmentationPipeline

__all__ = [
    "GlaucomaCDRPipeline",
    "DiabeticRetinopathyPipeline",
    "AMDDetectionPipeline",
    "CataractScreeningPipeline",
    "VesselSegmentationPipeline"
]
