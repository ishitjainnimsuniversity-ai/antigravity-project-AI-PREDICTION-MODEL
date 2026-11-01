"""
Production Test Suite for Ophthalmic Deep Learning Pipeline
===========================================================
Executes end-to-end integration tests across all 10 clinical engineering tasks.
"""

import os
import sys
import tempfile
import unittest
import numpy as np
import cv2
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from dataset_manager.preprocessor import RetinalPreprocessor
from dataset_manager.deduplicator import ImageDeduplicator
from dataset_manager.label_normalizer import LabelNormalizer
from dataset_manager.splits_builder import DatasetSplitsBuilder
from models.classification import build_retinal_classifier
from models.segmentation import RetinalUNet, RetinalAttentionUNet
from models.uncertainty import MCDropoutSampler, TemperatureScaler, ExpectedCalibrationError, compute_brier_score
from tasks.glaucoma_cdr import GlaucomaCDRPipeline
from tasks.dr_grading import DiabeticRetinopathyPipeline
from tasks.amd_detection import AMDDetectionPipeline
from tasks.cataract_screening import CataractScreeningPipeline
from tasks.vessel_segmentation import VesselSegmentationPipeline
from export.exporter import ModelExporter


class TestOphthalmicPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Create a synthetic fundus image (circular orange disk with disc and vessels)
        cls.img_rgb = np.zeros((512, 512, 3), dtype=np.uint8)
        cv2.circle(cls.img_rgb, (256, 256), 230, (200, 110, 40), -1)
        # Optic disc
        cv2.circle(cls.img_rgb, (350, 256), 40, (240, 220, 150), -1)
        # Optic cup
        cv2.circle(cls.img_rgb, (350, 256), 16, (255, 250, 220), -1)
        # Microvascular branches
        cv2.line(cls.img_rgb, (350, 256), (150, 180), (120, 30, 20), 3)
        cv2.line(cls.img_rgb, (350, 256), (180, 340), (110, 25, 15), 3)

    def test_01_preprocessor(self):
        preproc = RetinalPreprocessor(target_size=(512, 512))
        res = preproc.preprocess_pipeline(self.img_rgb)
        self.assertEqual(res["enhanced_fundus"].shape, (512, 512, 3))
        self.assertIsNotNone(res["fov_mask"])
        self.assertIn("optic_disc_center", res)

    def test_02_deduplicator(self):
        dedup = ImageDeduplicator()
        h1 = dedup.compute_dhash(self.img_rgb)
        h2 = dedup.compute_dhash(self.img_rgb.copy())
        self.assertEqual(dedup.hamming_distance(h1, h2), 0)

    def test_03_label_normalizer(self):
        norm = LabelNormalizer()
        self.assertEqual(norm.normalize_label("Proliferative DR"), "diabetic_retinopathy")
        self.assertEqual(norm.normalize_label("Glaucomatous"), "glaucoma")
        self.assertEqual(norm.normalize_label("Healthy"), "normal")

    def test_04_classification_backbone(self):
        model = build_retinal_classifier("efficientnetv2", num_classes=5, pretrained=False)
        inp = torch.randn(2, 3, 512, 512)
        out = model(inp)
        self.assertEqual(out.shape, (2, 5))

    def test_05_segmentation_attention_unet(self):
        model = RetinalAttentionUNet(in_channels=3, out_channels=2)
        inp = torch.randn(1, 3, 256, 256)
        out = model(inp)
        self.assertEqual(out.shape, (1, 2, 256, 256))

    def test_06_uncertainty_mc_dropout(self):
        model = build_retinal_classifier("efficientnetv2", num_classes=5, pretrained=False)
        sampler = MCDropoutSampler(model, num_samples=5)
        inp = torch.randn(1, 3, 512, 512)
        res = sampler.sample(inp)
        self.assertIn("mean_probs", res)
        self.assertIn("ci_95_lower", res)
        self.assertEqual(res["mean_probs"].shape, (1, 5))

    def test_07_ece_and_brier(self):
        ece_calc = ExpectedCalibrationError(num_bins=5)
        probs = np.array([[0.8, 0.2], [0.3, 0.7], [0.9, 0.1], [0.4, 0.6]])
        labels = np.array([0, 1, 0, 0])
        res = ece_calc.compute(probs, labels)
        self.assertTrue(0.0 <= res["ece"] <= 1.0)
        brier = compute_brier_score(probs, labels)
        self.assertTrue(0.0 <= brier <= 2.0)

    def test_08_clinical_tasks(self):
        glau_task = GlaucomaCDRPipeline()
        g_res = glau_task.process_fundus(self.img_rgb)
        self.assertIn("cdr", g_res)
        self.assertTrue(0.0 <= g_res["cdr"] <= 1.0)

        dr_task = DiabeticRetinopathyPipeline()
        dr_res = dr_task.grade(self.img_rgb)
        self.assertIn("icdr_grade", dr_res)

        vessel_task = VesselSegmentationPipeline()
        v_res = vessel_task.segment(self.img_rgb)
        self.assertIn("vessel_density_pct", v_res)

    def test_09_onnx_export(self):
        model = build_retinal_classifier("efficientnetv2", num_classes=5, pretrained=False)
        with tempfile.TemporaryDirectory() as tmp_dir:
            onnx_path = os.path.join(tmp_dir, "test_model.onnx")
            ModelExporter.export_to_onnx(model, onnx_path, input_shape=(1, 3, 256, 256))
            self.assertTrue(os.path.exists(onnx_path))
            ver = ModelExporter.verify_onnx(onnx_path, model, input_shape=(1, 3, 256, 256))
            self.assertTrue(ver["valid"])


if __name__ == "__main__":
    unittest.main()
