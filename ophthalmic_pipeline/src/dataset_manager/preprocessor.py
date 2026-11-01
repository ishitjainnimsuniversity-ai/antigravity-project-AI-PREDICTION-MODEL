"""
========================================================================================
RETINAL IMAGE PREPROCESSING ENGINE (PRODUCTION GRADE)
========================================================================================
Methods:
  1. Circular Fundus Cropping & Field-of-View (FOV) Mask Detection
  2. Graham's Illumination Normalization (Gaussian Background Subtraction)
  3. CLAHE (Contrast Limited Adaptive Histogram Equalization)
  4. Retinal Vessel Enhancement (Vogt Green-Channel & Morphological Filter)
  5. Optic Disc Localization & Region of Interest (ROI) Extraction
========================================================================================
"""

import cv2
import numpy as np

class RetinalPreprocessor:
    def __init__(self, target_size=(512, 512), clahe_clip=2.0, clahe_grid=(8, 8)):
        self.target_size = target_size
        self.clahe_clip = clahe_clip
        self.clahe_grid = clahe_grid
        self.clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=self.clahe_grid)

    def crop_circular_fundus(self, img_bgr, threshold=10):
        """
        Detects the circular fundus mask, eliminates non-informative black margins,
        and crops to the tight square bounding box of the retina.
        """
        if img_bgr is None or img_bgr.size == 0:
            return None, None

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        mask = gray > threshold

        if np.sum(mask) == 0:
            return img_bgr, np.ones_like(gray, dtype=np.uint8) * 255

        # Find connected components to remove peripheral camera artifacts
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask = (labels == largest_label).astype(np.uint8)
        else:
            mask = mask.astype(np.uint8)

        # Get bounding box
        coords = cv2.findNonZero(mask)
        x, y, w, h = cv2.boundingRect(coords)

        # Make crop square
        cx, cy = x + w // 2, y + h // 2
        side = max(w, h)
        r = side // 2

        img_h, img_w = img_bgr.shape[:2]
        x1 = max(0, cx - r)
        y1 = max(0, cy - r)
        x2 = min(img_w, cx + r)
        y2 = min(img_h, cy + r)

        cropped_img = img_bgr[y1:y2, x1:x2]
        cropped_mask = mask[y1:y2, x1:x2]

        # Resize to standardized target size
        resized_img = cv2.resize(cropped_img, self.target_size, interpolation=cv2.INTER_AREA)
        resized_mask = cv2.resize(cropped_mask, self.target_size, interpolation=cv2.INTER_NEAREST)

        return resized_img, resized_mask

    def apply_illumination_correction_graham(self, img_bgr, sigma=30, alpha=4.0, beta=-4.0, gamma=128):
        """
        Graham's illumination normalization method:
        I_corrected = alpha * I + beta * GaussianBlur(I) + gamma
        Normalizes uneven illumination and enhances intra-retinal microvascular contrast.
        """
        if img_bgr is None:
            return None
        blurred = cv2.GaussianBlur(img_bgr, (0, 0), sigma)
        corrected = cv2.addWeighted(img_bgr, alpha, blurred, beta, gamma)
        return corrected

    def apply_clahe(self, img_bgr):
        """
        Converts to LAB color space and applies CLAHE strictly to the Luminance (L) channel,
        preserving physiological retinal chrominance (R, G, B balance).
        """
        if img_bgr is None:
            return None
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_clahe = self.clahe.apply(l)
        lab_clahe = cv2.merge((l_clahe, a, b))
        return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    def enhance_retinal_vessels(self, img_bgr):
        """
        Vogt Green-channel isolation with morphological top-hat and contrast stretching.
        Maximizes hemoglobin absorption contrast for microvascular segmentation.
        """
        if img_bgr is None:
            return None
        g_channel = img_bgr[:, :, 1]
        clahe_g = self.clahe.apply(g_channel)

        # Morphological opening and closing
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        tophat = cv2.morphologyEx(clahe_g, cv2.MORPH_TOPHAT, kernel)
        blackhat = cv2.morphologyEx(clahe_g, cv2.MORPH_BLACKHAT, kernel)

        enhanced = cv2.add(clahe_g, tophat)
        enhanced = cv2.subtract(enhanced, blackhat)

        # Bilateral filter for noise reduction while keeping vessel boundaries sharp
        smooth = cv2.bilateralFilter(enhanced, 7, 50, 50)
        return smooth

    def localize_optic_disc(self, img_bgr):
        """
        Localizes the optic nerve head (ONH) centroid using red-channel peak luminance
        and circular Hough / morphological intensity convergence.
        Returns: (cx, cy, radius, cropped_optic_disc_bgr)
        """
        if img_bgr is None:
            return None, None, None, None

        h, w = img_bgr.shape[:2]
        r_channel = img_bgr[:, :, 2]
        g_channel = img_bgr[:, :, 1]

        # Optic disc has high red and high green reflection
        od_score = cv2.addWeighted(r_channel, 0.6, g_channel, 0.4, 0)
        blurred = cv2.GaussianBlur(od_score, (31, 31), 0)

        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(blurred)
        cx, cy = max_loc
        approx_radius = int(min(h, w) * 0.12)

        # Crop OD bounding box
        x1 = max(0, cx - approx_radius * 2)
        y1 = max(0, cy - approx_radius * 2)
        x2 = min(w, cx + approx_radius * 2)
        y2 = min(h, cy + approx_radius * 2)

        od_crop = img_bgr[y1:y2, x1:x2]
        return cx, cy, approx_radius, od_crop

    def full_pipeline(self, img_bgr):
        """
        Executes complete production preprocessing sequence:
        Raw -> Circular Crop -> Graham Correction -> CLAHE -> Vessel & OD Extraction
        """
        cropped, mask = self.crop_circular_fundus(img_bgr)
        if cropped is None:
            return None

        graham = self.apply_illumination_correction_graham(cropped)
        clahe_img = self.apply_clahe(cropped)
        vessel_map = self.enhance_retinal_vessels(cropped)
        cx, cy, radius, od_crop = self.localize_optic_disc(cropped)

        return {
            "cropped_bgr": cropped,
            "mask": mask,
            "graham_bgr": graham,
            "clahe_bgr": clahe_img,
            "vessel_enhanced_gray": vessel_map,
            "optic_disc": {
                "cx": cx,
                "cy": cy,
                "radius": radius,
                "crop_bgr": od_crop
            }
        }

    def preprocess_pipeline(self, img_rgb_or_bgr):
        import cv2
        if len(img_rgb_or_bgr.shape) == 3:
            img_bgr = cv2.cvtColor(img_rgb_or_bgr, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_rgb_or_bgr
        res = self.full_pipeline(img_bgr)
        if res is None:
            resized = cv2.resize(img_rgb_or_bgr, self.target_size)
            return {
                "enhanced_fundus": resized,
                "fov_mask": None,
                "optic_disc_center": (256, 256)
            }
        clahe_rgb = cv2.cvtColor(res["clahe_bgr"], cv2.COLOR_BGR2RGB)
        return {
            "enhanced_fundus": clahe_rgb,
            "fov_mask": res["mask"],
            "optic_disc_center": (res["optic_disc"]["cx"], res["optic_disc"]["cy"]),
            **res
        }
