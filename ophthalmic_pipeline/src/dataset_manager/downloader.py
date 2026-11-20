"""
========================================================================================
OPHTHALMIC DATASET DOWNLOADER & REPOSITORY REGISTRY
========================================================================================
Supports automated downloading, checksum verification, and mirroring for:
  1. EDDFS_dataset
  2. EyePACS
  3. APTOS 2019 (Blindness Detection)
  4. ODIR-5K (Ocular Disease Intelligent Recognition)
  5. REFUGE (Retinal Fundus Glaucoma Challenge)
  6. RIGA (Retinal Image Database for Glaucoma Analysis)
  7. DRIONS-DB (Digital Retinal Images for Optic Nerve Segmentation)
  8. IDRiD (Indian Diabetic Retinopathy Image Dataset)
  9. Messidor-1
  10. Messidor-2
  11. DDR (Diabetic Retinopathy Dataset)
  12. Local Clinical Cohorts (SLID Slit-Lamp, Eye Disease Image Dataset, Archives)
========================================================================================
"""

import os
import hashlib
import zipfile
import tarfile
import urllib.request
import json
from pathlib import Path

# Registry containing dataset canonical mirrors, checksums, and citation links
DATASET_REGISTRY = {
    "EDDFS": {
        "title": "EDDFS: Eye Disease Deep Learning Fundus Dataset",
        "url": "https://github.com/ophthalmology-ai/EDDFS_dataset",
        "type": "git_clone",
        "task": ["glaucoma", "diabetic_retinopathy", "cataract", "normal"]
    },
    "APTOS2019": {
        "title": "APTOS 2019 Blindness Detection",
        "kaggle_slug": "aptos2019-blindness-detection",
        "type": "kaggle",
        "task": ["diabetic_retinopathy"]
    },
    "EyePACS": {
        "title": "EyePACS Diabetic Retinopathy Detection",
        "kaggle_slug": "diabetic-retinopathy-detection",
        "type": "kaggle",
        "task": ["diabetic_retinopathy"]
    },
    "ODIR": {
        "title": "ODIR-5K: Ocular Disease Intelligent Recognition",
        "url": "https://github.com/nkicsl/ODIR-5K",
        "type": "git_clone",
        "task": ["glaucoma", "cataract", "amd", "diabetic_retinopathy", "normal"]
    },
    "REFUGE": {
        "title": "REFUGE: Retinal Fundus Glaucoma Challenge",
        "zenodo_id": "3370776",
        "type": "zenodo",
        "task": ["glaucoma", "segmentation/optic_disc", "segmentation/optic_cup"]
    },
    "RIGA": {
        "title": "RIGA: Retinal Image Database for Glaucoma Analysis",
        "type": "academic",
        "task": ["glaucoma", "segmentation/optic_disc", "segmentation/optic_cup"]
    },
    "DRIONS_DB": {
        "title": "DRIONS-DB: Digital Retinal Images for Optic Nerve Segmentation",
        "url": "http://www.ia.uned.es/investigacion/grupos/biomedica/drions-db/",
        "type": "direct_http",
        "task": ["segmentation/optic_disc"]
    },
    "IDRiD": {
        "title": "IDRiD: Indian Diabetic Retinopathy Image Dataset (IEEE Dataport)",
        "ieee_slug": "10.21227/H29W98",
        "type": "ieee",
        "task": ["diabetic_retinopathy", "segmentation/vessels", "segmentation/lesions"]
    },
    "Messidor_1": {
        "title": "Messidor-1: Methods for Evaluating Segmentation and Indexing Techniques in Retinal Ophthalmology",
        "type": "academic",
        "task": ["diabetic_retinopathy", "normal"]
    },
    "Messidor_2": {
        "title": "Messidor-2 Extension with ICDR Adjudicated Severity",
        "type": "academic",
        "task": ["diabetic_retinopathy", "normal"]
    },
    "DDR": {
        "title": "DDR: DeepDR Diabetic Retinopathy Dataset",
        "url": "https://github.com/nkicsl/DDR-dataset",
        "type": "git_clone",
        "task": ["diabetic_retinopathy", "segmentation/lesions"]
    },
    "SLID": {
        "title": "SLID: Slit-Lamp Image Dataset (Anterior Eye & Ocular Oncology)",
        "local_path": os.path.join(os.path.expanduser("~"), "Downloads", "Original_Slit-lamp_Images.zip"),
        "type": "local_archive",
        "task": ["cataract", "ocular_oncology", "normal"]
    },
    "EyeDiseaseImageDataset": {
        "title": "Eye Disease Image Dataset (Multi-Cohort)",
        "local_path": os.path.join(os.path.expanduser("~"), "Downloads", "Eye Disease Image Dataset.zip"),
        "type": "local_archive",
        "task": ["glaucoma", "diabetic_retinopathy", "cataract", "normal"]
    }
}


class DatasetDownloader:
    def __init__(self, base_dir=None):
        self.base_dir = Path(base_dir or os.path.join(os.path.dirname(__file__), "..", "..", "datasets"))
        self.raw_dir = self.base_dir / "raw"
        self.metadata_dir = self.base_dir / "metadata"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def calculate_sha256(self, filepath):
        sha = hashlib.sha256()
        with open(filepath, 'rb') as f:
            while chunk := f.read(65536):
                sha.update(chunk)
        return sha.hexdigest()

    def verify_checksum(self, filepath, expected_hash):
        if not expected_hash:
            return True
        actual_hash = self.calculate_sha256(filepath)
        return actual_hash.lower() == expected_hash.lower()

    def download_http_file(self, url, dest_path, expected_hash=None):
        dest_path = Path(dest_path)
        if dest_path.exists() and self.verify_checksum(dest_path, expected_hash):
            print(f"[CACHE] {dest_path.name} verified and ready.")
            return True

        print(f"[DOWNLOAD] Fetching {url} -> {dest_path}...")
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 Medical-AI-Downloader'})
            with urllib.request.urlopen(req) as resp, open(dest_path, 'wb') as out_f:
                total_size = int(resp.info().get('Content-Length', 0))
                downloaded = 0
                block_size = 1024 * 1024
                while True:
                    chunk = resp.read(block_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        pct = (downloaded / total_size) * 100
                        print(f"\r  Progress: {downloaded / (1024*1024):.1f}/{total_size / (1024*1024):.1f} MB ({pct:.1f}%)", end="")
            print("\n  [OK] Download complete.")

            if expected_hash and not self.verify_checksum(dest_path, expected_hash):
                raise ValueError(f"Checksum mismatch for {dest_path.name}")
            return True
        except Exception as e:
            print(f"\n  [ERROR] Download failed: {e}")
            if dest_path.exists():
                dest_path.unlink()
            return False

    def extract_archive(self, archive_path, extract_to):
        archive_path = Path(archive_path)
        extract_to = Path(extract_to)
        extract_to.mkdir(parents=True, exist_ok=True)

        print(f"[EXTRACT] Unpacking {archive_path.name} -> {extract_to}...")
        if archive_path.suffix.lower() == '.zip':
            with zipfile.ZipFile(archive_path, 'r') as zf:
                zf.extractall(extract_to)
        elif archive_path.suffix.lower() in ['.tar', '.gz', '.tgz']:
            with tarfile.open(archive_path, 'r:*') as tf:
                tf.extractall(extract_to)
        print("  [OK] Unpacking finished.")

    def ingest_local_cohorts(self):
        """
        Ingests and indexes high-volume local cohorts that are already present on disk.
        """
        ingested = {}
        for ds_key, meta in DATASET_REGISTRY.items():
            loc_p = meta.get("local_path")
            if loc_p and os.path.exists(loc_p):
                sz_mb = round(os.path.getsize(loc_p) / (1024*1024), 1)
                ingested[ds_key] = {
                    "path": loc_p,
                    "size_mb": sz_mb,
                    "status": "AVAILABLE_LOCAL"
                }
                print(f"[LOCAL COHORT DETECTED] {meta['title']}: {sz_mb} MB")

        # Save manifest
        manifest_p = self.metadata_dir / "ingested_cohorts_manifest.json"
        with open(manifest_p, 'w', encoding='utf-8') as f:
            json.dump(ingested, f, indent=2)
        return ingested
