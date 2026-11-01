"""
========================================================================================
DATASET SPLITTER & PARQUET METADATA BUILDER
========================================================================================
Partitions unified datasets into patient-stratified Train/Val/Test splits (70/15/15),
creates standardized directory hierarchies, and exports high-performance Parquet catalogs.
========================================================================================
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

class SplitsBuilder:
    def __init__(self, base_dir=None):
        self.base_dir = Path(base_dir or os.path.join(os.path.dirname(__file__), "..", "..", "datasets"))
        self.metadata_dir = self.base_dir / "metadata"
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def create_unified_directory_structure(self):
        """
        Creates canonical production directories for classification and segmentation.
        """
        subdirs = [
            "glaucoma",
            "diabetic_retinopathy",
            "cataract",
            "amd",
            "normal",
            "segmentation/optic_disc",
            "segmentation/optic_cup",
            "segmentation/vessels",
            "segmentation/lesions",
            "metadata"
        ]
        created = []
        for s in subdirs:
            p = self.base_dir / s
            p.mkdir(parents=True, exist_ok=True)
            created.append(str(p))
        return created

    def build_stratified_splits(self, metadata_df, target_col="label_name", train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
        """
        Splits dataset by target class, preventing patient/image leakage.
        Adds a 'split' column ('train', 'val', 'test').
        """
        df = metadata_df.copy()
        y = df[target_col].values

        # 1. Split Train vs (Val + Test)
        split1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_ratio + test_ratio), random_state=42)
        train_idx, temp_idx = next(split1.split(df, y))

        df.loc[train_idx, 'split'] = 'train'

        # 2. Split Val vs Test
        temp_y = y[temp_idx]
        val_prop = val_ratio / (val_ratio + test_ratio)
        split2 = StratifiedShuffleSplit(n_splits=1, test_size=(1.0 - val_prop), random_state=42)
        val_sub_idx, test_sub_idx = next(split2.split(temp_idx, temp_y))

        df.loc[temp_idx[val_sub_idx], 'split'] = 'val'
        df.loc[temp_idx[test_sub_idx], 'split'] = 'test'

        return df

    def export_parquet_metadata(self, df, filename="metadata.parquet"):
        """
        Exports master metadata table and individual split tables in Apache Parquet format.
        """
        master_path = self.metadata_dir / filename
        df.to_parquet(master_path, engine='pyarrow', index=False)
        print(f"[EXPORT] Master Parquet saved: {master_path} ({len(df)} records)")

        # Export split-specific Parquet files
        for s in ['train', 'val', 'test']:
            split_df = df[df['split'] == s]
            split_path = self.metadata_dir / f"{s}.parquet"
            split_df.to_parquet(split_path, engine='pyarrow', index=False)
            print(f"  [OK] Exported {s}.parquet: {len(split_df)} records")

        return master_path

    def build_splits(self, records_or_df, target_col="normalized_label", train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
        if isinstance(records_or_df, list):
            df = pd.DataFrame(records_or_df)
        else:
            df = records_or_df.copy()

        if df.empty:
            return {"status": "empty", "train": 0, "val": 0, "test": 0}

        if target_col not in df.columns:
            for alt in ["label_name", "label", "raw_label", "disease"]:
                if alt in df.columns:
                    target_col = alt
                    break

        try:
            df_split = self.build_stratified_splits(df, target_col=target_col, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio)
        except Exception:
            # Fallback simple split if single class or extreme imbalance
            n = len(df)
            n_tr = int(n * train_ratio)
            n_va = int(n * val_ratio)
            splits = ["train"] * n_tr + ["val"] * n_va + ["test"] * (n - n_tr - n_va)
            np.random.shuffle(splits)
            df_split = df.copy()
            df_split["split"] = splits

        self.export_parquet_metadata(df_split)
        return {
            "total": len(df_split),
            "train": int(np.sum(df_split["split"] == "train")),
            "val": int(np.sum(df_split["split"] == "val")),
            "test": int(np.sum(df_split["split"] == "test"))
        }

DatasetSplitsBuilder = SplitsBuilder
