"""
IDSecure AI — OCR Engine (Model B)
Uses PaddleOCR as primary engine when installed, with Tesseract (pytesseract) fallback.
Extracts printed text, bounding boxes, confidences, and structured Indian ID fields.
Never guesses missing fields; returns None when unreliable.
"""

import re
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

try:
    from paddleocr import PaddleOCR  # type: ignore
    _HAS_PADDLE = True
except Exception:
    _HAS_PADDLE = False

try:
    import pytesseract
    _HAS_TESSERACT = True
except Exception:
    _HAS_TESSERACT = False


class OCREngine:
    def __init__(self, use_paddle: bool = True):
        self._paddle = None
        self.backend = "unavailable"
        if use_paddle and _HAS_PADDLE:
            try:
                self._paddle = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
                self.backend = "paddleocr"
            except Exception:
                self._paddle = None
        if self._paddle is None and _HAS_TESSERACT:
            self.backend = "tesseract"

    def extract_raw(self, image: np.ndarray) -> Dict[str, Any]:
        lines: List[str] = []
        boxes: List[Dict[str, Any]] = []

        if self._paddle is not None:
            result = self._paddle.ocr(image, cls=True)
            if result and result[0]:
                for item in result[0]:
                    pts, (txt, conf) = item[0], item[1]
                    lines.append(txt)
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    boxes.append({
                        "text": txt,
                        "confidence": round(float(conf), 4),
                        "bbox": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                    })
        elif _HAS_TESSERACT:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            data = pytesseract.image_to_data(rgb, output_type=pytesseract.Output.DICT)
            line_map: Dict[tuple, List[tuple]] = {}
            for i in range(len(data["text"])):
                txt = data["text"][i].strip()
                conf = float(data["conf"][i]) if str(data["conf"][i]) != "-1" else 0.0
                if not txt or conf < 20.0:
                    continue
                key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
                box = (
                    data["left"][i],
                    data["top"][i],
                    data["left"][i] + data["width"][i],
                    data["top"][i] + data["height"][i],
                )
                line_map.setdefault(key, []).append((txt, conf / 100.0, box))

            for _, words in line_map.items():
                line_txt = " ".join(w[0] for w in words)
                avg_conf = sum(w[1] for w in words) / len(words)
                x1 = min(w[2][0] for w in words)
                y1 = min(w[2][1] for w in words)
                x2 = max(w[2][2] for w in words)
                y2 = max(w[2][3] for w in words)
                lines.append(line_txt)
                boxes.append({
                    "text": line_txt,
                    "confidence": round(avg_conf, 4),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                })

        full_text = "\n".join(lines)
        avg_conf = round(sum(b["confidence"] for b in boxes) / len(boxes), 4) if boxes else 0.0
        return {
            "backend": self.backend,
            "raw_text": full_text,
            "lines": lines,
            "bounding_boxes": boxes,
            "average_confidence": avg_conf,
        }

    def parse_fields(self, raw_ocr: Dict[str, Any], document_type: str) -> Dict[str, Any]:
        text = raw_ocr.get("raw_text", "")
        boxes = raw_ocr.get("bounding_boxes", [])
        text_lines = [
            re.sub(r"^[^\w]+", "", re.sub(r"\s+", " ", line).strip())
            for line in text.splitlines()
        ]
        label_pattern = re.compile(
            r"^(?:SURNAME|GIVEN\s+NAME|FULL\s+NAME|NAME|NATIONALITY|SEX|GENDER|"
            r"DATE\s+OF\s+BIRTH|DOB|BIRTH|DATE\s+OF\s+EXPIRY|EXPIRY|VALID\s+TILL|"
            r"VALID\s+THRU|PASSPORT(?:\s*(?:NO\.?|NUMBER))?|ADDRESS|CONSTITUENCY|"
            r"PLACE\s+OF\s+ISSUE)\b",
            re.IGNORECASE,
        )

        fields: Dict[str, Optional[str]] = {
            "name": None,
            "date_of_birth": None,
            "document_number": None,
            "expiry_date": None,
            "address": None,
        }
        field_conf: Dict[str, float] = {}

        def _find_box_conf(substr: str) -> float:
            for b in boxes:
                if substr.lower() in b["text"].lower():
                    return b["confidence"]
            return raw_ocr.get("average_confidence", 0.0)

        def _value_after_label(pattern: str) -> Optional[str]:
            for index, line in enumerate(text_lines):
                match = re.match(rf"^\s*(?:{pattern})\s*(?:[:#]\s*)?(.*?)\s*$", line, re.IGNORECASE)
                if not match:
                    continue
                value = match.group(1).strip(" .:-")
                if value and not label_pattern.match(value):
                    return value
                for following_line in text_lines[index + 1:]:
                    if not following_line:
                        continue
                    if label_pattern.match(following_line):
                        break
                    return following_line
            return None

        def _clean_name(candidate: Optional[str]) -> Optional[str]:
            if not candidate:
                return None
            candidate = re.sub(r"\s+", " ", candidate).strip(" .,:;-")
            if label_pattern.match(candidate):
                return None
            if not re.fullmatch(r"[A-Za-z][A-Za-z .'-]{1,59}", candidate):
                return None
            return candidate

        # Document number extraction tailored by document type
        if document_type == "AADHAAR":
            m = re.search(r"\b([2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4})\b", text)
            if m:
                fields["document_number"] = re.sub(r"[\s-]", "", m.group(1))
                field_conf["document_number"] = _find_box_conf(m.group(1))
        elif document_type == "PAN":
            m = re.search(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b", text)
            if m:
                fields["document_number"] = m.group(1)
                field_conf["document_number"] = _find_box_conf(m.group(1))
        elif document_type == "PASSPORT":
            passport_number_text = _value_after_label(r"passport\s*(?:no\.?|number)|passport")
            number_source = passport_number_text or text
            m = re.search(
                r"(?<![A-Z0-9])(?:[A-Z][\s-]?\d{7}|\d{4}[\s-]?\d{4})(?![A-Z0-9])",
                number_source,
                re.IGNORECASE,
            )
            if not m:
                m = re.search(r"\b[A-Z]\d{7}\b", text, re.IGNORECASE)
            if m:
                fields["document_number"] = re.sub(r"[\s-]", "", m.group(0)).upper()
                field_conf["document_number"] = _find_box_conf(m.group(0))
        elif document_type == "DRIVING_LICENCE":
            m = re.search(r"\b([A-Z]{2}[-\s]?\d{2}[-\s]?\d{4}\d{7})\b", text)
            if m:
                fields["document_number"] = m.group(1)
                field_conf["document_number"] = _find_box_conf(m.group(1))
        elif document_type == "VOTER_ID":
            m = re.search(r"\b([A-Z]{3}[0-9]{7})\b", text)
            if m:
                fields["document_number"] = m.group(1)
                field_conf["document_number"] = _find_box_conf(m.group(1))

        # Dates (DOB & Expiry)
        dob_match = re.search(
            r"(?:DOB|Date of Birth|Birth)[:\s]*(\d{2}[/-]\d{2}[/-]\d{4}|\d{4}[/-]\d{2}[/-]\d{2})",
            text,
            re.IGNORECASE,
        )
        if dob_match:
            fields["date_of_birth"] = self._normalize_date(dob_match.group(1))
            field_conf["date_of_birth"] = _find_box_conf(dob_match.group(1))

        exp_match = re.search(
            r"(?:Expiry|Date of Expiry|Valid Till|Valid Thru)[:\s]*(\d{2}[/-]\d{2}[/-]\d{4}|\d{4}[/-]\d{2}[/-]\d{2})",
            text,
            re.IGNORECASE,
        )
        if exp_match:
            fields["expiry_date"] = self._normalize_date(exp_match.group(1))
            field_conf["expiry_date"] = _find_box_conf(exp_match.group(1))

        # Name extraction
        if document_type == "PASSPORT":
            given_name = _clean_name(_value_after_label(r"given\s+name"))
            surname = _clean_name(_value_after_label(r"surname"))
            if given_name and surname:
                fields["name"] = f"{given_name} {surname}"
                field_conf["name"] = min(_find_box_conf(given_name), _find_box_conf(surname))
            else:
                fields["name"] = _clean_name(_value_after_label(r"full\s+name|name"))
        else:
            fields["name"] = _clean_name(_value_after_label(r"full\s+name|name"))
        if fields["name"] and "name" not in field_conf:
            field_conf["name"] = _find_box_conf(fields["name"])

        # Address extraction
        address = _value_after_label(r"address|constituency")
        if address and len(address) >= 5:
            fields["address"] = address.strip()
            field_conf["address"] = _find_box_conf(fields["address"][:12])

        return {
            "document_type": document_type,
            "ocr_backend": self.backend,
            "fields": fields,
            "field_confidence": field_conf,
            "bounding_boxes": boxes,
            "raw_text": text,
            "average_confidence": raw_ocr.get("average_confidence", 0.0),
        }

    @staticmethod
    def _normalize_date(raw: str) -> str:
        raw = raw.strip()
        m_iso = re.match(r"^(\d{4})[/-](\d{2})[/-](\d{2})$", raw)
        if m_iso:
            return f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"
        m_dmy = re.match(r"^(\d{2})[/-](\d{2})[/-](\d{4})$", raw)
        if m_dmy:
            return f"{m_dmy.group(3)}-{m_dmy.group(2)}-{m_dmy.group(1)}"
        return raw
