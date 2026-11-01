"""
Production CLI Inference Script for Retinal & Ocular Scans
==========================================================
Usage:
    python scripts/run_inference.py --image "path/to/scan.jpg" --export-json "results.json"
"""

import os
import sys
import argparse
import json
import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from dataset_manager.preprocessor import RetinalPreprocessor
from tasks.glaucoma_cdr import GlaucomaCDRPipeline
from tasks.dr_grading import DiabeticRetinopathyPipeline
from tasks.amd_detection import AMDDetectionPipeline
from tasks.cataract_screening import CataractScreeningPipeline
from tasks.vessel_segmentation import VesselSegmentationPipeline


def main():
    parser = argparse.ArgumentParser(description="Clinical Ophthalmic Multi-Task Inference CLI")
    parser.add_argument("--image", type=str, required=True, help="Path to fundus or anterior eye image")
    parser.add_argument("--export-json", type=str, default=None, help="Optional output JSON path")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: Specified image file does not exist: {args.image}")
        sys.exit(1)

    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        print(f"Error: OpenCV could not read image: {args.image}")
        sys.exit(1)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    print("==================================================================")
    print("CLINICAL OPHTHALMOLOGY AI SUITE - INFERENCE ENGINE")
    print(f"Analyzing scan: {args.image} ({img_rgb.shape[1]}x{img_rgb.shape[0]} px)")
    print("==================================================================")

    # 1. Preprocessing
    preprocessor = RetinalPreprocessor(target_size=(512, 512))
    proc = preprocessor.preprocess_pipeline(img_rgb)
    fundus_clean = proc["enhanced_fundus"]

    # 2. Run All 5 Clinical Task Pipelines
    glaucoma_task = GlaucomaCDRPipeline()
    dr_task = DiabeticRetinopathyPipeline()
    amd_task = AMDDetectionPipeline()
    cataract_task = CataractScreeningPipeline()
    vessel_task = VesselSegmentationPipeline()

    glau_res = glaucoma_task.process_fundus(fundus_clean)
    dr_res = dr_task.grade(fundus_clean)
    amd_res = amd_task.detect(fundus_clean)
    cat_res = cataract_task.screen(img_rgb)
    vessel_res = vessel_task.segment(fundus_clean)

    # Convert non-serializable objects (numpy arrays) for JSON serialization
    vessel_summary = {
        "vessel_density_pct": vessel_res["vessel_density_pct"],
        "arteriovenous_ratio_avr": vessel_res["arteriovenous_ratio_avr"],
        "vascular_tortuosity_index": vessel_res["vascular_tortuosity_index"],
        "clinical_interpretation": vessel_res["clinical_interpretation"]
    }

    report = {
        "file": args.image,
        "glaucoma": {
            "cup_to_disc_ratio": glau_res["cdr"],
            "glaucoma_prob_pct": glau_res["glaucoma_probability_pct"],
            "isnt_rule_intact": glau_res["isnt_rule_intact"],
            "risk_tier": glau_res["risk_tier"]
        },
        "diabetic_retinopathy": {
            "icdr_grade": dr_res["icdr_grade"],
            "icdr_label": dr_res["icdr_label"],
            "confidence_pct": dr_res["confidence_pct"],
            "dme_risk": dr_res["dme_risk"],
            "recommendation": dr_res["clinical_recommendation"]
        },
        "amd": {
            "stage_id": amd_res["stage_id"],
            "stage_name": amd_res["stage_name"],
            "confidence_pct": amd_res["confidence_pct"],
            "areds_recommendation": amd_res["areds_recommendation"]
        },
        "cataract": {
            "cataract_stage": cat_res["cataract_stage"],
            "cataract_label": cat_res["cataract_label"],
            "locs_iii_grade": cat_res["opacity_metrics"]["locs_iii_grade"],
            "clinical_advice": cat_res["clinical_advice"]
        },
        "vessel_morphometry": vessel_summary
    }

    print("\n--- CLINICAL FINDINGS SUMMARY ---")
    print(f"1. Glaucoma Status:       {glau_res['risk_tier']} (CDR: {glau_res['cdr']:.2f})")
    print(f"2. Diabetic Retinopathy:  {dr_res['icdr_label']} ({dr_res['confidence_pct']}%)")
    print(f"3. Macula / AMD:          {amd_res['stage_name']} ({amd_res['confidence_pct']}%)")
    print(f"4. Crystalline Lens:      {cat_res['cataract_label']} (LOCS III: {cat_res['opacity_metrics']['locs_iii_grade']})")
    print(f"5. Retinal Vessels:       Density: {vessel_summary['vessel_density_pct']}% | AVR: {vessel_summary['arteriovenous_ratio_avr']}")
    print("---------------------------------")

    if args.export_json:
        with open(args.export_json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Full diagnostic report saved to: {args.export_json}")


if __name__ == "__main__":
    main()
