"""
IDSecure AI — End-to-End Inference Pipeline
Orchestrates: Preprocessing -> Classification -> OCR -> Conditional Passport MRZ ->
Tampering Forensics -> Explainable Verification Engine.
"""

import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

from ai_engine.classification.classifier import DocumentClassifier
from ai_engine.mrz.mrz_parser import parse_and_validate_mrz
from ai_engine.ocr.ocr_engine import OCREngine
from ai_engine.ocr.preprocessor import preprocess_document
from ai_engine.tampering.tampering_detector import TamperingDetector
from ai_engine.verification.verification_engine import VerificationEngine


class IDSecurePipeline:
    MAX_INFERENCE_DIMENSION = 2400

    def __init__(self, weights_root: str = "model_weights"):
        self.classifier = DocumentClassifier(weights_dir=f"{weights_root}/vit_document_classifier")
        self.ocr = OCREngine(use_paddle=True)
        self.tampering = TamperingDetector(weights_dir=f"{weights_root}/tampering_detector")
        self.verifier = VerificationEngine()

    @classmethod
    def _resize_for_inference(cls, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        longest_side = max(height, width)
        if longest_side <= cls.MAX_INFERENCE_DIMENSION:
            return image

        scale = cls.MAX_INFERENCE_DIMENSION / longest_side
        return cv2.resize(
            image,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )

    def process_image_file(
        self,
        image_path: str,
        heatmap_output_path: Optional[str] = None,
        apply_perspective: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        img = cv2.imread(image_path)
        if img is None:
            # Handle PDF first page via pdftoppm if applicable
            if str(image_path).lower().endswith(".pdf"):
                img = self._render_pdf_first_page(image_path)
            if img is None:
                return {
                    "verification": {
                        "status": "PROCESSING ERROR",
                        "confidence": 0.0,
                        "evidence": [{"source": "File Loader", "status": "FAIL", "detail": "Unable to decode uploaded image or PDF."}],
                        "consistency_checks": {},
                        "limitations": "File decoding failed.",
                    },
                    "processing_time_ms": round((time.perf_counter() - t0) * 1000, 2),
                }

        img = self._resize_for_inference(img)

        # 1. Preprocessing & Quality
        prep = preprocess_document(img, apply_perspective=apply_perspective)
        quality_info = {
            "quality_ok": prep.quality_ok,
            "quality_issues": prep.quality_issues,
            "metrics": prep.quality_metrics,
        }

        # 2. Raw OCR (used both for field extraction and classification cues)
        raw_ocr = self.ocr.extract_raw(prep.enhanced)

        # 3. Document Classification (Model A)
        cls_result = self.classifier.predict(prep.original, raw_ocr_text=raw_ocr.get("raw_text", ""))
        doc_type = cls_result["document_type"]

        # 4. Structured OCR Field Extraction (Model B)
        ocr_result = self.ocr.parse_fields(raw_ocr, document_type=doc_type)

        # 5. Conditional Passport MRZ (Model C) — strictly for PASSPORT only
        if doc_type == "PASSPORT":
            mrz_result = parse_and_validate_mrz(
                prep.original,
                ocr_fields=ocr_result.get("fields"),
                fallback_raw_text=raw_ocr.get("raw_text", ""),
            )
        else:
            mrz_result = {
                "applicable": False,
                "mrz_detected": False,
                "format": None,
                "raw_lines": [],
                "parsed_fields": {},
                "check_digits": {},
                "all_check_digits_valid": False,
                "ocr_cross_check": {},
                "note": f"MRZ validation is not applicable to {doc_type} documents.",
            }

        # 6. Tampering Forensics (Model D)
        tamper_result = self.tampering.analyze(prep.original, heatmap_output_path=heatmap_output_path)

        # 7. Explainable Verification Engine (Model E)
        verif_result = self.verifier.evaluate(
            quality=quality_info,
            classification=cls_result,
            ocr=ocr_result,
            mrz=mrz_result,
            tampering=tamper_result,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "quality": quality_info,
            "classification": cls_result,
            "ocr": ocr_result,
            "mrz": mrz_result,
            "tampering": tamper_result,
            "verification": verif_result,
            "model_versions": {
                "classification": cls_result["model_version"],
                "ocr": ocr_result["ocr_backend"],
                "mrz": "icao-doc9303-v1",
                "tampering": tamper_result["model_version"],
                "verification_engine": verif_result["engine_version"],
            },
            "processing_time_ms": elapsed_ms,
        }

    @staticmethod
    def _render_pdf_first_page(pdf_path: str) -> Optional[np.ndarray]:
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            out_prefix = str(Path(tmpdir) / "page")
            try:
                subprocess.run(
                    ["pdftoppm", "-png", "-f", "1", "-l", "1", "-r", "200", pdf_path, out_prefix],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                pngs = sorted(Path(tmpdir).glob("page*.png"))
                if pngs:
                    return cv2.imread(str(pngs[0]))
            except Exception:
                return None
        return None
