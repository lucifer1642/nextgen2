"""
IDSecure AI — Passport MRZ Recognition & ICAO Doc 9303 Validator (Model C)
Locates and crops the MRZ band, extracts TD1/TD2/TD3 lines, validates ICAO Doc 9303 check digits,
and cross-checks parsed fields against OCR output.
Only runs on Passport documents; never applies MRZ validation to Aadhaar, PAN, DL, or Voter ID.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import pytesseract
    _HAS_TESSERACT = True
except Exception:
    _HAS_TESSERACT = False


def icao_check_digit(field: str) -> int:
    weights = [7, 3, 1]
    total = 0
    for i, ch in enumerate(field):
        if "0" <= ch <= "9":
            val = ord(ch) - ord("0")
        elif "A" <= ch <= "Z":
            val = ord(ch) - ord("A") + 10
        else:
            val = 0
        total += val * weights[i % 3]
    return total % 10


def _yymmdd_to_iso(yymmdd: str, is_expiry: bool = False) -> Optional[str]:
    if not re.match(r"^\d{6}$", yymmdd):
        return None
    yy = int(yymmdd[:2])
    mm = yymmdd[2:4]
    dd = yymmdd[4:6]
    if is_expiry:
        century = 2000 if yy <= 60 else 1900
    else:
        century = 2000 if yy <= 26 else 1900
    return f"{century + yy:04d}-{mm}-{dd}"


def crop_mrz_region(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    # Standard passport TD3 MRZ occupies the bottom ~28% of the bio-data page
    return image[int(h * 0.68) : h, 0:w]


def extract_mrz_lines(image: np.ndarray, fallback_raw_text: str = "") -> List[str]:
    candidates: List[str] = []
    if _HAS_TESSERACT:
        mrz_crop = crop_mrz_region(image)
        mrz_crop = cv2.resize(mrz_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(mrz_crop, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cfg = "--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
        txt = pytesseract.image_to_string(thresh, config=cfg)
        for line in txt.splitlines():
            clean = re.sub(r"[^A-Z0-9<]", "", line.strip().upper())
            if len(clean) >= 28 and "<" in clean:
                candidates.append(clean)

    if len(candidates) < 2 and fallback_raw_text:
        for line in fallback_raw_text.splitlines():
            clean = re.sub(r"[^A-Z0-9<]", "", line.strip().upper())
            if len(clean) >= 28 and "<" in clean and clean not in candidates:
                candidates.append(clean)

    return candidates


def parse_and_validate_mrz(
    image: np.ndarray,
    ocr_fields: Optional[Dict[str, Optional[str]]] = None,
    fallback_raw_text: str = "",
) -> Dict[str, Any]:
    lines = extract_mrz_lines(image, fallback_raw_text=fallback_raw_text)
    if len(lines) < 2:
        return {
            "applicable": True,
            "mrz_detected": False,
            "format": None,
            "raw_lines": lines,
            "parsed_fields": {},
            "check_digits": {},
            "all_check_digits_valid": False,
            "ocr_cross_check": {},
            "note": "No valid TD1/TD2/TD3 MRZ lines could be reliably isolated.",
        }

    # Detect TD3 (2 lines x ~44 chars), TD2 (2 lines x ~36 chars), or TD1 (3 lines x ~30 chars)
    l1, l2 = lines[-2], lines[-1]
    if len(lines) >= 3 and len(lines[-3]) in range(28, 33) and len(l1) in range(28, 33):
        fmt = "TD1"
        l1, l2, l3 = lines[-3].ljust(30, "<")[:30], lines[-2].ljust(30, "<")[:30], lines[-1].ljust(30, "<")[:30]
        doc_no = l1[5:14]
        doc_cd_raw = l1[14]
        dob_raw = l2[0:6]
        dob_cd_raw = l2[6]
        sex = l2[7]
        exp_raw = l2[8:14]
        exp_cd_raw = l2[14]
        nationality = l2[15:18].replace("<", "")
        comp_str = l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29]
        comp_cd_raw = l2[29]
        name_raw = l3.replace("<", " ").strip()
    elif len(l1) >= 40 and len(l2) >= 40:
        fmt = "TD3"
        l1 = l1.ljust(44, "<")[:44]
        l2 = l2.ljust(44, "<")[:44]
        doc_no = l2[0:9]
        doc_cd_raw = l2[9]
        nationality = l2[10:13].replace("<", "")
        dob_raw = l2[13:19]
        dob_cd_raw = l2[19]
        sex = l2[20]
        exp_raw = l2[21:27]
        exp_cd_raw = l2[27]
        personal = l2[28:42]
        pers_cd_raw = l2[42]
        comp_str = doc_no + doc_cd_raw + dob_raw + dob_cd_raw + exp_raw + exp_cd_raw + personal + pers_cd_raw
        comp_cd_raw = l2[43]
        name_raw = l1[5:].replace("<<", " ").replace("<", " ").strip()
    else:
        fmt = "TD2"
        l1 = l1.ljust(36, "<")[:36]
        l2 = l2.ljust(36, "<")[:36]
        doc_no = l2[0:9]
        doc_cd_raw = l2[9]
        nationality = l2[10:13].replace("<", "")
        dob_raw = l2[13:19]
        dob_cd_raw = l2[19]
        sex = l2[20]
        exp_raw = l2[21:27]
        exp_cd_raw = l2[27]
        comp_str = doc_no + doc_cd_raw + dob_raw + dob_cd_raw + exp_raw + exp_cd_raw + l2[28:35]
        comp_cd_raw = l2[35]
        name_raw = l1[5:].replace("<<", " ").replace("<", " ").strip()

    def _check(field_val: str, expected_cd: str) -> Dict[str, Any]:
        computed = icao_check_digit(field_val)
        valid = expected_cd.isdigit() and int(expected_cd) == computed
        return {"expected": expected_cd, "computed": str(computed), "valid": valid}

    checks = {
        "document_number": _check(doc_no, doc_cd_raw),
        "date_of_birth": _check(dob_raw, dob_cd_raw),
        "expiry_date": _check(exp_raw, exp_cd_raw),
        "composite": _check(comp_str, comp_cd_raw),
    }

    parsed_fields = {
        "passport_number": doc_no.replace("<", ""),
        "name": re.sub(r"\s+", " ", name_raw).strip(),
        "nationality": nationality,
        "date_of_birth": _yymmdd_to_iso(dob_raw, is_expiry=False),
        "sex": sex if sex in ("M", "F", "X") else None,
        "expiry_date": _yymmdd_to_iso(exp_raw, is_expiry=True),
    }

    cross_check = {}
    if ocr_fields:
        if ocr_fields.get("document_number") and parsed_fields.get("passport_number"):
            cross_check["document_number_match"] = (
                ocr_fields["document_number"].strip().upper() == parsed_fields["passport_number"].strip().upper()
            )
        if ocr_fields.get("date_of_birth") and parsed_fields.get("date_of_birth"):
            cross_check["date_of_birth_match"] = ocr_fields["date_of_birth"] == parsed_fields["date_of_birth"]
        if ocr_fields.get("expiry_date") and parsed_fields.get("expiry_date"):
            cross_check["expiry_date_match"] = ocr_fields["expiry_date"] == parsed_fields["expiry_date"]

    return {
        "applicable": True,
        "mrz_detected": True,
        "format": fmt,
        "raw_lines": [l1, l2],
        "parsed_fields": parsed_fields,
        "check_digits": checks,
        "all_check_digits_valid": all(v["valid"] for v in checks.values()),
        "ocr_cross_check": cross_check,
        "note": "ICAO Doc 9303 check-digit validation verifies structural consistency only, not passport authenticity.",
    }
