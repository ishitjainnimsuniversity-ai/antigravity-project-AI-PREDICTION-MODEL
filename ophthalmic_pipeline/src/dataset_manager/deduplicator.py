"""
========================================================================================
IMAGE DEDUPLICATION ENGINE (PERCEPTUAL & CRYPTOGRAPHIC)
========================================================================================
Detects exact duplicates (SHA-256) and near-duplicates (perceptual dHash/pHash),
preventing data leakage across train/validation/test patient splits.
========================================================================================
"""

import hashlib
import cv2
import numpy as np
from pathlib import Path

class ImageDeduplicator:
    def __init__(self, hash_size=8, hamming_distance_threshold=3):
        self.hash_size = hash_size
        self.hamming_threshold = hamming_distance_threshold

    def compute_sha256(self, img_bytes):
        return hashlib.sha256(img_bytes).hexdigest()

    def compute_dhash(self, img_bgr):
        """
        Computes 64-bit difference hash (dHash).
        Resizes to 9x8, converts to grayscale, compares adjacent columns.
        """
        if img_bgr is None:
            return None
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (self.hash_size + 1, self.hash_size), interpolation=cv2.INTER_AREA)
        diff = resized[:, 1:] > resized[:, :-1]
        # Convert boolean 8x8 array to integer bitstring
        return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])

    def hamming_distance(self, hash1, hash2):
        if hash1 is None or hash2 is None:
            return 999
        return bin(hash1 ^ hash2).count('1')

    def find_duplicates(self, image_list):
        """
        image_list: list of (identifier, image_bgr or bytes)
        Returns:
          unique_items: list of identifiers
          duplicate_pairs: list of (orig_id, dup_id, distance)
        """
        seen_sha = {}
        seen_dhash = []
        unique_items = []
        duplicate_pairs = []

        for item_id, item_img in image_list:
            if isinstance(item_img, bytes):
                sha = self.compute_sha256(item_img)
                arr = np.frombuffer(item_img, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            else:
                img = item_img
                sha = hashlib.sha256(img.tobytes()).hexdigest()

            # 1. Exact Match
            if sha in seen_sha:
                duplicate_pairs.append((seen_sha[sha], item_id, 0))
                continue

            # 2. Perceptual Match
            dh = self.compute_dhash(img)
            is_dup = False
            for prev_id, prev_dh in seen_dhash:
                dist = self.hamming_distance(dh, prev_dh)
                if dist <= self.hamming_threshold:
                    duplicate_pairs.append((prev_id, item_id, dist))
                    is_dup = True
                    break

            if not is_dup:
                seen_sha[sha] = item_id
                seen_dhash.append((item_id, dh))
                unique_items.append(item_id)

        return unique_items, duplicate_pairs
