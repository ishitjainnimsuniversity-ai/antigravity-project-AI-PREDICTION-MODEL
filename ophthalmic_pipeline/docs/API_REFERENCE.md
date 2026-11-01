# Ophthalmic Deep Learning REST API Reference

The Autonomous Ophthalmology Service exposes high-throughput, production-ready REST endpoints conforming to OpenAPI 3.1 specifications.

Base URL: `http://localhost:8000`

---

## 1. System Health & Device Capability

### `GET /health`
Returns runtime execution provider, CUDA hardware acceleration, and task registry.

**Response (200 OK):**
```json
{
  "status": "healthy",
  "pytorch_version": "2.11.0",
  "cuda_available": true,
  "device_count": 1,
  "device_name": "NVIDIA GeForce RTX",
  "registered_tasks": [
    "glaucoma_cdr",
    "diabetic_retinopathy",
    "amd_detection",
    "cataract_screening",
    "vessel_segmentation"
  ]
}
```

---

## 2. Multi-Disease Classification & Uncertainty

### `POST /predict/classify`
Executes multi-disease diagnostic screening with Monte-Carlo Dropout Bayesian uncertainty quantification.

**Parameters:**
- `file` (multipart/form-data, required): Raw fundus or anterior ocular image.
- `mc_dropout` (query boolean, default: `true`): Enable $T=20$ Bayesian stochastic sampling draws.

**Response (200 OK):**
```json
{
  "filename": "fundus_scan_042.jpg",
  "primary_findings": {
    "diabetic_retinopathy": "No Apparent DR (Grade 0)",
    "dr_confidence": 94.2,
    "amd_status": "Normal Macula (No AMD)",
    "cataract_status": "Clear Crystalline Lens (No Cataract)",
    "glaucoma_risk": "Low Risk (Normal Neuroretinal Rim)",
    "cdr": 0.36
  },
  "uncertainty_metrics": {
    "confidence_mean": 0.942,
    "confidence_95_ci": [89.1, 99.3],
    "mc_dropout_active": true,
    "brier_score_estimate": 0.082,
    "ece_estimate": 0.041
  },
  "preprocessing_metadata": {
    "fov_circular_mask_applied": true,
    "illumination_corrected": true,
    "clahe_applied": true
  }
}
```

---

## 3. Automated Cup-to-Disc Ratio (CDR)

### `POST /predict/cdr`
Measures optic nerve head dimensions and calculates vertical Cup-to-Disc Ratio ($CDR = h_{\text{cup}} / h_{\text{disc}}$) alongside ISNT rule compliance.

**Parameters:**
- `file` (multipart/form-data, required): Fundus image containing the optic disc.

**Response (200 OK):**
```json
{
  "filename": "optic_disc_scan.png",
  "cup_to_disc_ratio": 0.42,
  "disc_height_px": 142,
  "cup_height_px": 60,
  "isnt_rule_intact": true,
  "risk_tier": "Low Risk (Normal Neuroretinal Rim)",
  "glaucoma_probability_pct": 14.5
}
```

---

## 4. Retinal Vessel Morphometry

### `POST /predict/segment`
Extracts microvascular tree, vessel density, arteriovenous ratio (AVR), and tortuosity.

**Parameters:**
- `file` (multipart/form-data, required): Fundus image.

**Response (200 OK):**
```json
{
  "filename": "retina_vessels.png",
  "vessel_density_pct": 14.8,
  "arteriovenous_ratio_avr": 0.69,
  "vascular_tortuosity_index": 1.12,
  "vessel_pixel_count": 42180,
  "clinical_interpretation": "Microvascular arborization normal; no arteriolar narrowing or severe tortuosity."
}
```

---

## 5. Dataset Manifest & Parquet Querying

### `GET /datasets/manifest`
Queries Parquet database for distribution across clinical cohorts and train/val/test splits.

**Response (200 OK):**
```json
{
  "total_images": 12654,
  "class_distribution": {
    "normal": 4210,
    "diabetic_retinopathy": 3480,
    "cataract": 2617,
    "glaucoma": 1450,
    "amd": 897
  },
  "split_distribution": {
    "train": 8858,
    "val": 1898,
    "test": 1898
  },
  "source_datasets": [
    "EyePACS", "APTOS", "REFUGE", "ODIR", "SLID_SlitLamp"
  ]
}
```
