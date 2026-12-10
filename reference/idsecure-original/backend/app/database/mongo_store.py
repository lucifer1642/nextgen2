"""
IDSecure AI — MongoDB Store (PyMongo)
Implements all 14 collections:
users, roles, permissions, documents, verification_cases, extracted_fields,
mrz_results, ai_predictions, anomaly_results, officer_reviews, audit_logs,
model_versions, dataset_versions, system_settings.
"""

import json
import secrets
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.app.core.config import MONGODB_DB_NAME, MONGODB_URI, RETENTION_DAYS
from backend.app.core.security import hash_password


class MongoStore:
    def __init__(self, uri: str = MONGODB_URI, db_name: str = MONGODB_DB_NAME):
        from pymongo import ASCENDING, DESCENDING, MongoClient

        self.client = MongoClient(uri, serverSelectionTimeoutMS=2000)
        # Verify connection immediately
        self.client.admin.command("ping")
        self.db = self.client[db_name]
        self.ASCENDING = ASCENDING
        self.DESCENDING = DESCENDING
        self._init_indexes_and_seed()

    def _next_seq(self, name: str) -> int:
        doc = self.db.counters.find_one_and_update(
            {"_id": name},
            {"$inc": {"seq": 1}},
            upsert=True,
            return_document=True,
        )
        return int(doc["seq"])

    def _init_indexes_and_seed(self):
        self.db.users.create_index("email", unique=True)
        self.db.roles.create_index("name", unique=True)
        self.db.documents.create_index("file_uuid", unique=True)
        self.db.verification_cases.create_index("case_code", unique=True)
        self.db.verification_cases.create_index("document_category")
        self.db.verification_cases.create_index("verification_status")
        self.db.audit_logs.create_index([("created_at", self.DESCENDING)])

        now = datetime.now(timezone.utc).isoformat()
        roles = [
            ("Administrator", "Full system administration, user & policy management"),
            ("Verification Officer", "Upload, screen, and process identity documents"),
            ("Reviewer", "Review cases, correct OCR fields, and record officer decisions"),
        ]
        for name, desc in roles:
            self.db.roles.update_one({"name": name}, {"$setOnInsert": {"name": name, "description": desc}}, upsert=True)

        perms = [
            ("verification:upload", "Upload and screen documents"),
            ("verification:review", "Record human officer review decisions"),
            ("reports:download", "Download PDF verification reports"),
            ("admin:manage", "Manage users, roles, retention policies, and audit logs"),
        ]
        for code, desc in perms:
            self.db.permissions.update_one({"code": code}, {"$setOnInsert": {"code": code, "description": desc}}, upsert=True)

        if self.db.users.count_documents({}) == 0:
            defaults = [
                ("admin@idsecure.gov.in", "Dr. Rajesh Kulkarni (Admin)", "IdSecure@2026", "Administrator"),
                ("officer@idsecure.gov.in", "Ananya Sharma (Verification Officer)", "IdSecure@2026", "Verification Officer"),
                ("reviewer@idsecure.gov.in", "Vikram Nair (Senior Reviewer)", "IdSecure@2026", "Reviewer"),
            ]
            for email, fname, pwd, role in defaults:
                self.db.users.insert_one({
                    "id": self._next_seq("users"),
                    "email": email,
                    "full_name": fname,
                    "password_hash": hash_password(pwd),
                    "role": role,
                    "is_active": True,
                    "created_at": now,
                })

        if self.db.model_versions.count_documents({}) == 0:
            models = [
                ("Document Classifier (ViT / OCR-Visual)", "vit-base-fallback-ocr-visual-v1", "idsecure-syn-v1", 1.0, 1.0, 42.0, "ACTIVE"),
                ("OCR Engine (Tesseract / PaddleOCR)", "tesseract-openbharat-v1", "idsecure-syn-v1", 0.90, 0.90, 480.0, "ACTIVE"),
                ("Passport MRZ Parser (ICAO 9303)", "icao-doc9303-v1", "idsecure-syn-v1", 1.0, 1.0, 95.0, "ACTIVE"),
                ("Tampering Forensics (ELA + SRM)", "forensic-ela-noise-v1", "idsecure-syn-v1", 0.35, 0.33, 65.0, "ACTIVE"),
                ("Verification Engine (Explainable Rules)", "explainable-rules-v1.0", "idsecure-syn-v1", 1.0, 1.0, 5.0, "ACTIVE"),
            ]
            for idx, (mname, ver, dver, vscore, tscore, ms, st) in enumerate(models, start=1):
                self.db.model_versions.insert_one({
                    "id": idx,
                    "model_name": mname,
                    "version": ver,
                    "dataset_version": dver,
                    "val_score": vscore,
                    "test_score": tscore,
                    "avg_inference_ms": ms,
                    "status": st,
                    "last_trained_at": now,
                })

        if self.db.dataset_versions.count_documents({}) == 0:
            self.db.dataset_versions.insert_one({
                "id": 1,
                "name": "IDSecure Local + Synthetic Baseline",
                "version": "idsecure-syn-v1",
                "total_images": 52,
                "splits_summary": json.dumps({"train": 28, "val": 6, "test": 7}),
                "created_at": now,
            })

        self.db.system_settings.update_one(
            {"key": "retention_days"},
            {"$setOnInsert": {"key": "retention_days", "value": str(RETENTION_DAYS), "updated_at": now}},
            upsert=True,
        )

    # ---- Auth & Users ----
    def get_user_by_email(self, email: str) -> Optional[Dict]:
        return self.db.users.find_one({"email": email.strip().lower()}, {"_id": 0})

    def list_users(self) -> List[Dict]:
        return list(
            self.db.users.find({}, {"_id": 0, "password_hash": 0}).sort("id", self.ASCENDING)
        )

    def create_user(self, email: str, full_name: str, password: str, role: str) -> Dict:
        if not self.db.roles.find_one({"name": role}):
            raise ValueError(f"Unknown role '{role}'.")
        clean_email = email.strip().lower()
        if self.db.users.find_one({"email": clean_email}):
            raise ValueError("Email already registered.")
        now = datetime.now(timezone.utc).isoformat()
        doc = {
            "id": self._next_seq("users"),
            "email": clean_email,
            "full_name": full_name,
            "password_hash": hash_password(password),
            "role": role,
            "is_active": True,
            "created_at": now,
        }
        self.db.users.insert_one(doc)
        doc.pop("_id", None)
        doc.pop("password_hash", None)
        return doc

    def update_user(self, user_id: int, full_name: Optional[str], role: Optional[str], is_active: Optional[bool]) -> bool:
        updates: Dict[str, Any] = {}
        if full_name is not None:
            updates["full_name"] = full_name
        if role is not None:
            if not self.db.roles.find_one({"name": role}):
                raise ValueError(f"Unknown role '{role}'.")
            updates["role"] = role
        if is_active is not None:
            updates["is_active"] = bool(is_active)
        res = self.db.users.update_one({"id": user_id}, {"$set": updates} if updates else {"$set": {}})
        return res.matched_count > 0

    # ---- Documents & Cases ----
    def save_document(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        doc_copy = dict(doc)
        doc_copy["id"] = self._next_seq("documents")
        self.db.documents.insert_one(doc_copy)
        doc_copy.pop("_id", None)
        return doc_copy

    def get_document_by_uuid(self, file_uuid: str) -> Optional[Dict[str, Any]]:
        return self.db.documents.find_one({"file_uuid": file_uuid}, {"_id": 0})

    def persist_case(self, doc_row: Dict[str, Any], result: Dict[str, Any], user_id: int) -> str:
        now = datetime.now(timezone.utc).isoformat()
        case_code = f"IDS-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{secrets.token_hex(3).upper()}"
        cls_res = result.get("classification", {})
        ocr_res = result.get("ocr", {})
        mrz_res = result.get("mrz", {})
        tamp_res = result.get("tampering", {})
        verif_res = result.get("verification", {})

        case_id = self._next_seq("verification_cases")
        self.db.verification_cases.insert_one({
            "id": case_id,
            "case_code": case_code,
            "document_id": doc_row["id"],
            "file_uuid": doc_row["file_uuid"],
            "original_filename": doc_row["original_filename"],
            "mime_type": doc_row["mime_type"],
            "created_by": user_id,
            "document_category": cls_res.get("document_type", "UNSUPPORTED"),
            "verification_status": verif_res.get("status", "PROCESSING ERROR"),
            "overall_confidence": float(verif_res.get("confidence", 0.0)),
            "processing_time_ms": float(result.get("processing_time_ms", 0.0)),
            "quality": result.get("quality", {}),
            "consistency_checks": verif_res.get("consistency_checks", {}),
            "evidence": verif_res.get("evidence", []),
            "limitations": verif_res.get("limitations", ""),
            "review_status": "PENDING",
            "created_at": now,
            "updated_at": now,
        })

        fields = ocr_res.get("fields", {})
        f_conf = ocr_res.get("field_confidence", {})
        for fname, fval in fields.items():
            self.db.extracted_fields.insert_one({
                "id": self._next_seq("extracted_fields"),
                "case_id": case_id,
                "field_name": fname,
                "original_value": fval,
                "corrected_value": None,
                "confidence": float(f_conf.get(fname, ocr_res.get("average_confidence", 0.0))),
                "is_corrected": 0,
                "updated_at": now,
            })

        self.db.mrz_results.insert_one({
            "case_id": case_id,
            "applicable": bool(mrz_res.get("applicable")),
            "mrz_detected": bool(mrz_res.get("mrz_detected")),
            "format": mrz_res.get("format"),
            "raw_lines": mrz_res.get("raw_lines", []),
            "parsed_fields": mrz_res.get("parsed_fields", {}),
            "check_digits": mrz_res.get("check_digits", {}),
            "all_check_digits_valid": bool(mrz_res.get("all_check_digits_valid")),
            "ocr_cross_check": mrz_res.get("ocr_cross_check", {}),
            "note": mrz_res.get("note", ""),
        })

        self.db.ai_predictions.insert_one({
            "case_id": case_id,
            "model_name": "document_classifier",
            "model_version": cls_res.get("model_version", "v1"),
            "prediction_label": cls_res.get("document_type", "UNSUPPORTED"),
            "confidence": float(cls_res.get("confidence", 0.0)),
            "raw_output": cls_res,
            "created_at": now,
        })

        self.db.anomaly_results.insert_one({
            "case_id": case_id,
            "anomaly_score": float(tamp_res.get("anomaly_score", 0.0)),
            "confidence": float(tamp_res.get("confidence", 0.0)),
            "suspicious_regions": tamp_res.get("suspicious_regions", []),
            "heatmap_path": tamp_res.get("heatmap_path"),
            "model_version": tamp_res.get("model_version", "v1"),
            "limitations": tamp_res.get("limitations", ""),
        })
        return case_code

    def load_full_case(self, case_identifier: str) -> Optional[Dict[str, Any]]:
        query = {"id": int(case_identifier)} if case_identifier.isdigit() else {"case_code": case_identifier}
        c = self.db.verification_cases.find_one(query, {"_id": 0})
        if not c:
            return None
        cid = c["id"]
        fields = list(self.db.extracted_fields.find({"case_id": cid}, {"_id": 0}))
        mrz = self.db.mrz_results.find_one({"case_id": cid}, {"_id": 0, "case_id": 0}) or {}
        anom = self.db.anomaly_results.find_one({"case_id": cid}, {"_id": 0, "case_id": 0}) or {}
        preds = list(self.db.ai_predictions.find({"case_id": cid}, {"_id": 0}))
        reviews = list(self.db.officer_reviews.find({"case_id": cid}, {"_id": 0}).sort("created_at", self.DESCENDING))

        import os
        hp = anom.get("heatmap_path")
        anom_out = {
            "anomaly_score": anom.get("anomaly_score", 0.0),
            "confidence": anom.get("confidence", 0.0),
            "suspicious_regions": anom.get("suspicious_regions", []),
            "has_heatmap": bool(hp and os.path.exists(hp)),
            "heatmap_path": hp,
            "model_version": anom.get("model_version", ""),
            "limitations": anom.get("limitations", ""),
        }
        return {**c, "extracted_fields": fields, "mrz": mrz, "anomaly": anom_out, "ai_predictions": preds, "reviews": reviews}

    def submit_review(self, case_identifier: str, reviewer_id: int, reviewer_name: str, reviewer_email: str, decision: str, notes: Optional[str], field_corrections: Dict[str, str]) -> Optional[Dict[str, Any]]:
        case = self.load_full_case(case_identifier)
        if not case:
            return None
        now = datetime.now(timezone.utc).isoformat()
        cid = case["id"]
        for fname, new_val in field_corrections.items():
            self.db.extracted_fields.update_one(
                {"case_id": cid, "field_name": fname},
                {"$set": {"corrected_value": new_val, "is_corrected": 1, "corrected_by": reviewer_id, "updated_at": now}},
            )
        self.db.officer_reviews.insert_one({
            "id": self._next_seq("officer_reviews"),
            "case_id": cid,
            "reviewer_id": reviewer_id,
            "reviewer_name": reviewer_name,
            "reviewer_email": reviewer_email,
            "decision": decision,
            "notes": notes,
            "corrections": field_corrections,
            "created_at": now,
        })
        self.db.verification_cases.update_one({"id": cid}, {"$set": {"review_status": decision, "updated_at": now}})
        return self.load_full_case(case["case_code"])

    def list_history(self, search: Optional[str], category: Optional[str], status_filter: Optional[str], page: int, page_size: int) -> Dict[str, Any]:
        query: Dict[str, Any] = {}
        if search:
            query["$or"] = [
                {"case_code": {"$regex": search, "$options": "i"}},
                {"original_filename": {"$regex": search, "$options": "i"}},
            ]
        if category and category != "ALL":
            query["document_category"] = category
        if status_filter and status_filter != "ALL":
            query["verification_status"] = status_filter

        total = self.db.verification_cases.count_documents(query)
        skip = max(0, (page - 1) * page_size)
        rows = list(
            self.db.verification_cases.find(
                query,
                {"_id": 0, "id": 1, "case_code": 1, "document_category": 1, "verification_status": 1, "overall_confidence": 1, "processing_time_ms": 1, "review_status": 1, "created_at": 1, "original_filename": 1},
            )
            .sort("created_at", self.DESCENDING)
            .skip(skip)
            .limit(page_size)
        )
        return {"total": total, "page": page, "page_size": page_size, "items": rows}

    def dashboard_summary(self) -> Dict[str, Any]:
        total = self.db.verification_cases.count_documents({})
        awaiting = self.db.verification_cases.count_documents({"review_status": "PENDING"})
        completed = self.db.verification_cases.count_documents({"review_status": {"$ne": "PENDING"}})
        errors = self.db.verification_cases.count_documents({"verification_status": "PROCESSING ERROR"})

        avg_pipe = list(self.db.verification_cases.aggregate([{"$group": {"_id": None, "avg_ms": {"$avg": "$processing_time_ms"}}}]))
        avg_ms = round(float(avg_pipe[0]["avg_ms"]), 2) if avg_pipe else 0.0

        cats = list(self.db.verification_cases.aggregate([{"$group": {"_id": "$document_category", "value": {"$sum": 1}}}, {"$project": {"_id": 0, "name": "$_id", "value": 1}}]))
        statuses = list(self.db.verification_cases.aggregate([{"$group": {"_id": "$verification_status", "value": {"$sum": 1}}}, {"$project": {"_id": 0, "name": "$_id", "value": 1}}]))
        daily = list(
            self.db.verification_cases.aggregate([
                {"$group": {"_id": {"$substr": ["$created_at", 0, 10]}, "count": {"$sum": 1}}},
                {"$sort": {"_id": 1}},
                {"$project": {"_id": 0, "date": "$_id", "count": 1}},
            ])
        )
        recent = list(
            self.db.verification_cases.find(
                {},
                {"_id": 0, "case_code": 1, "document_category": 1, "verification_status": 1, "review_status": 1, "overall_confidence": 1, "processing_time_ms": 1, "created_at": 1, "original_filename": 1},
            )
            .sort("created_at", self.DESCENDING)
            .limit(8)
        )
        return {
            "total_processed": total,
            "awaiting_review": awaiting,
            "completed_screenings": completed,
            "processing_errors": errors,
            "avg_processing_time_ms": avg_ms,
            "category_distribution": cats,
            "status_distribution": statuses,
            "daily_activity": daily[-14:],
            "recent_cases": recent,
        }

    def log_audit(self, user_id: Optional[int], user_email: Optional[str], action: str, resource_type: str, resource_id: Optional[str] = None, details: Optional[str] = None, ip_address: Optional[str] = None):
        self.db.audit_logs.insert_one({
            "id": self._next_seq("audit_logs"),
            "user_id": user_id,
            "user_email": user_email,
            "action": action,
            "resource_type": resource_type,
            "resource_id": resource_id,
            "details": details,
            "ip_address": ip_address,
            "created_at": datetime.now(timezone.utc).isoformat(),
        })

    def get_audit_logs(self, limit: int = 100) -> Dict[str, Any]:
        logs = list(self.db.audit_logs.find({}, {"_id": 0}).sort("created_at", self.DESCENDING).limit(limit))
        setting = self.db.system_settings.find_one({"key": "retention_days"}, {"_id": 0})
        return {"logs": logs, "retention_days": int(setting["value"]) if setting else RETENTION_DAYS}

    def update_retention(self, days: int):
        now = datetime.now(timezone.utc).isoformat()
        self.db.system_settings.update_one(
            {"key": "retention_days"},
            {"$set": {"value": str(days), "updated_at": now}},
            upsert=True,
        )

    def get_models_and_datasets(self) -> Dict[str, Any]:
        models = list(self.db.model_versions.find({}, {"_id": 0}).sort("id", self.ASCENDING))
        datasets = list(self.db.dataset_versions.find({}, {"_id": 0}).sort("id", self.DESCENDING))
        return {"models": models, "datasets": datasets}
