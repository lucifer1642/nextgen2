"""
IDSecure AI — Explainable Verification Engine (Model E)
Combines document classification, OCR extraction quality, MRZ validation (when applicable),
cross-field consistency, expiry check, image quality, and tampering assessment.
Outputs strictly one of:
  1. REVIEW READY
  2. MANUAL REVIEW REQUIRED
  3. INSUFFICIENT IMAGE QUALITY
  4. UNSUPPORTED DOCUMENT
  5. PROCESSING ERROR
Never generates an automatic genuine/fake verdict.
"""

from datetime import date, datetime
from typing import Any, Dict, List


class VerificationEngine:
    VERSION = "explainable-rules-v1.0"

    def evaluate(
        self,
        quality: Dict[str, Any],
        classification: Dict[str, Any],
        ocr: Dict[str, Any],
        mrz: Dict[str, Any],
        tampering: Dict[str, Any],
    ) -> Dict[str, Any]:
        evidence: List[Dict[str, str]] = []
        consistency_checks: Dict[str, Any] = {}

        doc_type = classification.get("document_type", "UNSUPPORTED")
        doc_conf = float(classification.get("confidence", 0.0))

        # 1. Image quality check
        if not quality.get("quality_ok", True):
            for issue in quality.get("quality_issues", []):
                evidence.append({"source": "Image Quality", "status": "FAIL", "detail": issue})
            return self._build_result(
                status="INSUFFICIENT IMAGE QUALITY",
                confidence=0.90,
                evidence=evidence,
                consistency_checks=consistency_checks,
            )
        evidence.append({
            "source": "Image Quality",
            "status": "PASS",
            "detail": f"Resolution {quality['metrics']['width']}x{quality['metrics']['height']}, blur variance {quality['metrics']['blur_variance']}",
        })

        # 2. Unsupported document check
        if doc_type in ("UNSUPPORTED", "OTHER") or doc_conf < 0.30:
            evidence.append({
                "source": "Document Classification",
                "status": "WARN",
                "detail": f"Detected '{doc_type}' with confidence {doc_conf:.2%}.",
            })
            return self._build_result(
                status="UNSUPPORTED DOCUMENT",
                confidence=round(max(0.5, 1.0 - doc_conf), 4),
                evidence=evidence,
                consistency_checks=consistency_checks,
            )

        evidence.append({
            "source": "Document Classification",
            "status": "PASS",
            "detail": f"Classified as {doc_type} ({doc_conf:.2%} confidence).",
        })

        # 3. OCR extraction check
        fields = ocr.get("fields", {})
        extracted_count = sum(1 for v in fields.values() if v)
        ocr_conf = float(ocr.get("average_confidence", 0.0))
        consistency_checks["ocr_fields_extracted"] = extracted_count
        if extracted_count < 2 or ocr_conf < 0.45:
            evidence.append({
                "source": "OCR Engine",
                "status": "WARN",
                "detail": f"Only {extracted_count} fields extracted (avg confidence {ocr_conf:.2%}).",
            })
        else:
            evidence.append({
                "source": "OCR Engine",
                "status": "PASS",
                "detail": f"Extracted {extracted_count} fields (avg confidence {ocr_conf:.2%}).",
            })

        # 4. Expiry date check (if present)
        expiry_str = fields.get("expiry_date") or (mrz.get("parsed_fields", {}) or {}).get("expiry_date")
        if expiry_str:
            try:
                exp_dt = datetime.strptime(expiry_str, "%Y-%m-%d").date()
                is_expired = exp_dt < date.today()
                consistency_checks["is_expired"] = is_expired
                evidence.append({
                    "source": "Expiry Check",
                    "status": "WARN" if is_expired else "PASS",
                    "detail": f"Document expiry {expiry_str} ({'EXPIRED' if is_expired else 'within validity'}).",
                })
            except ValueError:
                consistency_checks["is_expired"] = None

        # 5. MRZ check (strictly Passport only)
        mrz_issue = False
        if doc_type == "PASSPORT":
            if not mrz.get("mrz_detected"):
                mrz_issue = True
                evidence.append({
                    "source": "Passport MRZ",
                    "status": "WARN",
                    "detail": "MRZ band was not reliably detected on passport image.",
                })
            else:
                all_valid = mrz.get("all_check_digits_valid", False)
                consistency_checks["mrz_check_digits_valid"] = all_valid
                consistency_checks["mrz_ocr_cross_check"] = mrz.get("ocr_cross_check", {})
                if not all_valid:
                    mrz_issue = True
                    evidence.append({
                        "source": "Passport MRZ",
                        "status": "WARN",
                        "detail": "One or more ICAO Doc 9303 check digits failed validation.",
                    })
                else:
                    evidence.append({
                        "source": "Passport MRZ",
                        "status": "PASS",
                        "detail": f"ICAO {mrz.get('format')} MRZ check digits valid (structural check only).",
                    })
                for k, matched in (mrz.get("ocr_cross_check") or {}).items():
                    if matched is False:
                        mrz_issue = True
                        evidence.append({
                            "source": "Cross-Field Consistency",
                            "status": "WARN",
                            "detail": f"Mismatch between visual OCR and MRZ on {k}.",
                        })

        # 6. Tampering assessment
        anomaly_score = float(tampering.get("anomaly_score", 0.0))
        suspicious_count = len(tampering.get("suspicious_regions", []))
        consistency_checks["anomaly_score"] = anomaly_score
        tamper_flagged = anomaly_score >= 0.58 or suspicious_count >= 2
        evidence.append({
            "source": "Tampering Forensics",
            "status": "WARN" if tamper_flagged else "PASS",
            "detail": f"Anomaly score {anomaly_score:.2f} with {suspicious_count} localized region(s).",
        })

        # Final Decision-Support Status
        needs_manual = (
            tamper_flagged
            or mrz_issue
            or extracted_count < 2
            or consistency_checks.get("is_expired") is True
            or doc_conf < 0.60
        )

        final_status = "MANUAL REVIEW REQUIRED" if needs_manual else "REVIEW READY"
        combined_conf = round(min(0.95, max(0.35, (doc_conf + ocr_conf + (1.0 - anomaly_score)) / 3.0)), 4)
        return self._build_result(
            status=final_status,
            confidence=combined_conf,
            evidence=evidence,
            consistency_checks=consistency_checks,
        )

    def _build_result(
        self,
        status: str,
        confidence: float,
        evidence: List[Dict[str, str]],
        consistency_checks: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "status": status,
            "confidence": confidence,
            "engine_version": self.VERSION,
            "evidence": evidence,
            "consistency_checks": consistency_checks,
            "limitations": (
                "IDSecure AI is an academic decision-support screening tool, not an official identity authority. "
                "Image analysis and MRZ check-digit validation do not prove citizenship, legal identity, or "
                "government database validity. Final determination rests with an authorized human officer."
            ),
        }
