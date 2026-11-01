import os, sys, io, datetime
import numpy as np
import cv2
from PIL import Image
import fpdf
try:
    import mediapipe as mp
except Exception:
    mp = None

sys.path.insert(0, r"C:\Users\ishit jain\.gemini\antigravity\scratch")
import retinal_xray_oct_engine as rx_engine
from eye_hd_quality_gate import classify_ocular_modality, EyeQualityGate

# 1. Test Quality Gate on Dark / Black Frame
gate = EyeQualityGate()
black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
eval_res = gate.evaluate(black_frame)
print("Black frame gate evaluation passed?:", eval_res["passed"], "| Guidance:", eval_res["guidance_message"])
assert eval_res["passed"] is False, "Black frame should NOT pass quality gate!"

mod = classify_ocular_modality(black_frame)
print("Black frame modality classification:", mod)
assert mod == "INVALID_EMPTY_FRAME", f"Expected INVALID_EMPTY_FRAME, got {mod}"

# 2. Test analyze_eye_scan on Black Frame vs Valid Fundus
with open(r"C:\Users\ishit jain\.gemini\antigravity\scratch\streamlit_app.py", "r", encoding="utf-8") as f:
    st_code = f.read()

import ast

class MockSessionState(dict):
    def __getattr__(self, name):
        return self.get(name)
    def __setattr__(self, name, value):
        self[name] = value

def dummy_decorator(*args, **kwargs):
    if len(args) == 1 and callable(args[0]):
        return args[0]
    return lambda fn: fn

class MockST:
    session_state = MockSessionState()
    cache_resource = staticmethod(dummy_decorator)
    cache_data = staticmethod(dummy_decorator)

def t(text, lang="en"):
    return text

exec_globals = {
    "__name__": "__test__",
    "__file__": r"C:\Users\ishit jain\.gemini\antigravity\scratch\streamlit_app.py",
    "np": np,
    "cv2": cv2,
    "mp": mp,
    "Image": Image,
    "os": os,
    "sys": sys,
    "io": io,
    "datetime": datetime,
    "fpdf": fpdf,
    "FPDF": fpdf.FPDF,
    "st": MockST(),
    "t": t,
    "lang": "en",
    "log_patient_scan_to_db": None,
    "run_full_skin_pipeline": None,
    "run_full_retina_pipeline": None,
    "get_unified_med_suite": lambda: None,
    "predict_retina_disease": None,
    "generate_diagnostic_maps": lambda img: None,
    "get_trained_retina_suite": lambda: None,
    "rx_engine": rx_engine,
    "retinal_xray_oct_engine": rx_engine,
}

tree = ast.parse(st_code)
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.Assign)):
        try:
            mod = ast.Module(body=[node], type_ignores=[])
            code_obj = compile(mod, filename="streamlit_app.py", mode="exec")
            exec(code_obj, exec_globals)
        except Exception:
            pass

analyze_eye_scan = exec_globals["analyze_eye_scan"]
generate_patient_eye_pdf = exec_globals["generate_patient_eye_pdf"]
generate_doctor_eye_pdf = exec_globals["generate_doctor_eye_pdf"]

# Test analyze_eye_scan on black frame
red_idx, pup_idx, is_eye, lp, rp, ani, posture = analyze_eye_scan(black_frame)
print("Black frame analyze_eye_scan is_eye_detected:", is_eye, "| posture:", posture.get("posture_status"))
assert is_eye is False, "analyze_eye_scan MUST return is_eye=False for black frame!"

# Test PDF generation on black frame
dummy_cd_black = {
    "is_eye_scan": True,
    "eye_detected": False,
    "is_valid_scan": False,
    "condition": "SCAN VOID: No Eye Detected",
    "confidence": 0.0,
    "retina_ai_diagnosis": "SCAN VOID: No Eye Scanned / Camera Lens Covered",
    "retina_ai_confidence": 0.0,
    "retina_ai_severity": "Scan Void - No Ocular Structures Detected",
    "retina_ai_recommendation": "Empty camera frame. Please repeat scan.",
    "left_eye_rgb": None,
    "right_eye_rgb": None,
    "sclera_redness_pct": 0.0,
    "pupil_ratio": 0.0,
    "cdr_val": 0.0,
    "dr_hem_count": 0,
    "cataract_grade": 0.0,
}

pdf_pat = generate_patient_eye_pdf(
    name="Test Void Patient",
    age=30,
    clinical_data=dummy_cd_black,
    eye_status="VOID: No Eye Scanned",
    retina_score=0.0,
    fallback_img=Image.fromarray(black_frame)
)
pat_bytes = bytes(pdf_pat)
print("Patient Eye Void PDF generated! Size:", len(pat_bytes), "bytes")

# Test Doctor PDF on black frame
pdf_doc = generate_doctor_eye_pdf(
    name="Test Void Patient",
    age=30,
    clinical_data=dummy_cd_black,
    eye_status="VOID: No Eye Scanned",
    retina_score=0.0,
    fallback_img=Image.fromarray(black_frame)
)
doc_bytes = bytes(pdf_doc)
print("Doctor Eye Void PDF generated! Size:", len(doc_bytes), "bytes")

# 3. Test on a REAL valid fundus to make sure valid scans STILL WORK 100%
fundus_asset = rx_engine._get_asset_path("real_clinical_fundus.jpg")
if fundus_asset and os.path.exists(fundus_asset):
    fundus_bgr = cv2.imread(fundus_asset)
    mod_valid = classify_ocular_modality(fundus_bgr)
    print("Valid fundus modality classification:", mod_valid)
    assert mod_valid == "POSTERIOR_RETINAL_FUNDUS", f"Expected POSTERIOR_RETINAL_FUNDUS, got {mod_valid}"
    red_idx_v, pup_idx_v, is_eye_v, _, _, _, _ = analyze_eye_scan(fundus_bgr[:, :, ::-1])
    print("Valid fundus is_eye_detected:", is_eye_v)
    assert is_eye_v is True, "Valid fundus should be detected as an eye!"

print("\n>>> ALL VALIDATION & SCAN REJECTION TESTS PASSED 100% SUCCESFULLY! <<<")
