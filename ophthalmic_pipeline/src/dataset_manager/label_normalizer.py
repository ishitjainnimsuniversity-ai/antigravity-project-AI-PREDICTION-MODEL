"""
========================================================================================
CLINICAL OPHTHALMOLOGY LABEL NORMALIZATION ENGINE
========================================================================================
Harmonizes heterogeneous multi-center clinical diagnostic scales into standardized
evidence-based categories:
  - ICDR (International Clinical Diabetic Retinopathy Severity Scale: 0 to 4)
  - Glaucomatous Optic Neuropathy (GON: Binary & Quantitative CDR)
  - LOCS III Cataract Grading (Lens Opacities Classification System: 0 to 6)
  - AREDS (Age-Related Eye Disease Study AMD staging: 0 to 3)
========================================================================================
"""

class LabelNormalizer:
    @staticmethod
    def normalize_dr_grade(raw_label):
        """
        Maps diverse DR strings / numbers to standard ICDR (0 to 4)
        """
        if isinstance(raw_label, (int, float)):
            val = int(raw_label)
            return min(max(val, 0), 4)

        s = str(raw_label).lower().strip()
        if any(k in s for k in ["no dr", "normal", "healthy", "grade 0", "0"]):
            return 0 # No DR
        elif any(k in s for k in ["mild", "grade 1", "1"]):
            return 1 # Mild NPDR
        elif any(k in s for k in ["moderate", "grade 2", "2"]):
            return 2 # Moderate NPDR
        elif any(k in s for k in ["severe", "grade 3", "3"]):
            return 3 # Severe NPDR
        elif any(k in s for k in ["proliferative", "pdr", "grade 4", "4"]):
            return 4 # PDR
        return 0

    @staticmethod
    def normalize_glaucoma_status(raw_label):
        """
        Maps to binary (0: Normal Optic Nerve, 1: Glaucoma Suspect / Confirmed)
        """
        if isinstance(raw_label, (int, float)):
            return 1 if raw_label >= 1 else 0

        s = str(raw_label).lower().strip()
        if any(k in s for k in ["glaucoma", "cupping", "high cdr", "excavation", "gon", "disc edema"]):
            return 1
        return 0

    @staticmethod
    def normalize_cataract_grade(raw_label):
        """
        Maps to 0 (Clear Lens) vs 1 (Cataract Opacity)
        """
        if isinstance(raw_label, (int, float)):
            return 1 if raw_label >= 1.5 else 0

        s = str(raw_label).lower().strip()
        if any(k in s for k in ["cataract", "opacity", "nuclear sclerosis", "cortical"]):
            return 1
        return 0

    @staticmethod
    def normalize_amd_grade(raw_label):
        """
        Maps to 0 (No AMD) vs 1 (Drusen / Geographic Atrophy / Neovascular AMD)
        """
        if isinstance(raw_label, (int, float)):
            return 1 if raw_label >= 1 else 0

        s = str(raw_label).lower().strip()
        if any(k in s for k in ["amd", "macular degeneration", "drusen", "geographic atrophy", "macular scar"]):
            return 1
        return 0

    @staticmethod
    def normalize_label(raw_label):
        """
        Maps arbitrary clinical text or grade into canonical 5-class target:
        'normal', 'glaucoma', 'diabetic_retinopathy', 'cataract', 'amd'.
        """
        s = str(raw_label).lower().strip()
        if any(k in s for k in ["dr", "diabetic", "npdr", "pdr", "retinopathy", "hemorrhage", "exudate"]):
            return "diabetic_retinopathy"
        elif any(k in s for k in ["glaucoma", "glaucomatous", "cup", "excavation", "onh"]):
            return "glaucoma"
        elif any(k in s for k in ["cataract", "lens", "locs", "opacit"]):
            return "cataract"
        elif any(k in s for k in ["amd", "macular", "drusen", "fovea"]):
            return "amd"
        elif any(k in s for k in ["normal", "healthy", "clear", "control"]):
            return "normal"
        return "normal"
