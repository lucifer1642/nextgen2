"""
IDSecure AI — FastAPI Backend Application
Uses MongoDB (PyMongo) as primary database with automatic SQLite fallback for offline tests.
Provides authenticated REST APIs for document screening, OCR, Passport MRZ validation,
tampering forensics, explainable verification, officer review, PDF reports, analytics,
model monitoring, and RBAC administration.
"""

import hashlib
import json
import os
import secrets
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ai_engine.inference.pipeline import IDSecurePipeline
from ai_engine.mrz.mrz_parser import parse_and_validate_mrz
from ai_engine.ocr.preprocessor import preprocess_document
from backend.app.core.config import CORS_ORIGINS, HEATMAP_DIR, MAX_UPLOAD_BYTES, PDF_DIR, UPLOAD_DIR
from backend.app.core.security import (
    create_access_token,
    get_current_user,
    hash_password,
    require_roles,
    validate_file_signature,
    verify_password,
)
from backend.app.database.repository import get_store
from backend.app.database.schema_sql import get_conn, init_db, log_audit as sqlite_log_audit
from backend.app.services.pdf_report import generate_verification_pdf

app = FastAPI(
    title="IDSecure AI API",
    description="Academic Prototype for AI-Powered Identity Document Screening & Explainable Verification (MongoDB + FastAPI)",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

_pipeline = IDSecurePipeline()
_pipeline_lock = threading.Lock()
_mongo = None


@app.on_event("startup")
def on_startup():
    global _mongo
    _mongo = get_store()
    if _mongo is None:
        init_db()


def _audit(user_id: Optional[int], user_email: Optional[str], action: str, resource_type: str, resource_id: Optional[str] = None, details: Optional[str] = None, ip: Optional[str] = None):
    if _mongo is not None:
        _mongo.log_audit(user_id, user_email, action, resource_type, resource_id, details, ip)
    else:
        sqlite_log_audit(user_id, user_email, action, resource_type, resource_id, details, ip)


# ---------------- Pydantic Schemas ----------------
class LoginRequest(BaseModel):
    email: str
    password: str


class ProcessRequest(BaseModel):
    file_uuid: str
    apply_perspective: bool = False


class ReviewRequest(BaseModel):
    decision: str
    notes: Optional[str] = None
    field_corrections: Dict[str, str] = {}


class CreateUserRequest(BaseModel):
    email: str
    full_name: str
    password: str
    role: str


class UpdateUserRequest(BaseModel):
    full_name: Optional[str] = None
    role: Optional[str] = None
    is_active: Optional[bool] = None


class RetentionRequest(BaseModel):
    retention_days: int


# ---------------- Health ----------------
@app.get("/api/health")
def health():
    return {"status": "ok", "service": "IDSecure AI Backend", "database": "mongodb" if _mongo is not None else "sqlite_fallback"}


# ---------------- Authentication ----------------
@app.post("/api/auth/login")
def login(req: LoginRequest, request: Request):
    ip = request.client.host if request.client else None
    if _mongo is not None:
        row = _mongo.get_user_by_email(req.email)
    else:
        with get_conn() as conn:
            r = conn.execute(
                """SELECT u.id, u.email, u.full_name, u.password_hash, u.is_active, r.name as role
                   FROM users u JOIN roles r ON u.role_id = r.id WHERE u.email = ?""",
                (req.email.strip().lower(),),
            ).fetchone()
            row = dict(r) if r else None

    if not row or not verify_password(req.password, row["password_hash"]):
        _audit(None, req.email, "LOGIN_FAILED", "AUTH", None, "Invalid credentials", ip)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")
    if not row["is_active"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is disabled. Contact Administrator.")

    token = create_access_token({"sub": str(row["id"]), "email": row["email"], "full_name": row["full_name"], "role": row["role"]})
    _audit(row["id"], row["email"], "LOGIN_SUCCESS", "AUTH", str(row["id"]), f"Role={row['role']}", ip)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": row["id"], "email": row["email"], "full_name": row["full_name"], "role": row["role"]},
    }


@app.post("/api/auth/logout")
def logout(user: Dict = Depends(get_current_user), request: Request = None):
    _audit(int(user["sub"]), user["email"], "LOGOUT", "AUTH", user["sub"], None, request.client.host if request and request.client else None)
    return {"message": "Logged out successfully."}


@app.get("/api/auth/me")
def me(user: Dict = Depends(get_current_user)):
    return {"id": int(user["sub"]), "email": user["email"], "full_name": user["full_name"], "role": user["role"]}


# ---------------- Helper: Save & Process ----------------
def _save_upload_bytes(content: bytes, orig_filename: str, user_id: int) -> Dict[str, Any]:
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail=f"File exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024*1024)} MB).")

    ext = validate_file_signature(content, orig_filename)
    file_uuid = str(uuid.uuid4())
    safe_name = f"{file_uuid}{ext}"
    dest = UPLOAD_DIR / safe_name
    dest.write_bytes(content)

    sha256 = hashlib.sha256(content).hexdigest()
    mime = {".jpg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".pdf": "application/pdf"}[ext]
    now = datetime.now(timezone.utc).isoformat()
    doc_payload = {
        "file_uuid": file_uuid,
        "original_filename": orig_filename or safe_name,
        "mime_type": mime,
        "file_size_bytes": len(content),
        "sha256_hash": sha256,
        "storage_path": str(dest),
        "uploaded_by": user_id,
        "created_at": now,
    }

    if _mongo is not None:
        return _mongo.save_document(doc_payload)

    with get_conn() as conn:
        conn.execute(
            """INSERT INTO documents(file_uuid, original_filename, mime_type, file_size_bytes, sha256_hash, storage_path, uploaded_by, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (file_uuid, doc_payload["original_filename"], mime, len(content), sha256, str(dest), user_id, now),
        )
        conn.commit()
    return doc_payload


def _persist_case(doc_row: Dict[str, Any], result: Dict[str, Any], user_id: int) -> str:
    if _mongo is not None:
        return _mongo.persist_case(doc_row, result, user_id)

    now = datetime.now(timezone.utc).isoformat()
    case_code = f"IDS-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{secrets.token_hex(3).upper()}"
    cls_res = result.get("classification", {})
    ocr_res = result.get("ocr", {})
    mrz_res = result.get("mrz", {})
    tamp_res = result.get("tampering", {})
    verif_res = result.get("verification", {})

    doc_cat = cls_res.get("document_type", "UNSUPPORTED")
    ver_status = verif_res.get("status", "PROCESSING ERROR")
    conf = float(verif_res.get("confidence", 0.0))
    elapsed = float(result.get("processing_time_ms", 0.0))

    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO verification_cases(
                   case_code, document_id, created_by, document_category, verification_status,
                   overall_confidence, processing_time_ms, quality_json, consistency_json,
                   evidence_json, limitations, review_status, created_at, updated_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)""",
            (
                case_code, doc_row["id"], user_id, doc_cat, ver_status, conf, elapsed,
                json.dumps(result.get("quality", {})),
                json.dumps(verif_res.get("consistency_checks", {})),
                json.dumps(verif_res.get("evidence", [])),
                verif_res.get("limitations", ""), now, now,
            ),
        )
        case_id = cur.lastrowid

        fields = ocr_res.get("fields", {})
        f_conf = ocr_res.get("field_confidence", {})
        for fname, fval in fields.items():
            conn.execute(
                """INSERT INTO extracted_fields(case_id, field_name, original_value, corrected_value, confidence, bbox_json, is_corrected, updated_at)
                   VALUES (?, ?, ?, NULL, ?, ?, 0, ?)""",
                (case_id, fname, fval, float(f_conf.get(fname, ocr_res.get("average_confidence", 0.0))), "[]", now),
            )

        conn.execute(
            """INSERT INTO mrz_results(case_id, applicable, mrz_detected, mrz_format, raw_lines_json, parsed_fields_json, check_digits_json, all_valid, ocr_cross_check_json, note)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                case_id,
                1 if mrz_res.get("applicable") else 0,
                1 if mrz_res.get("mrz_detected") else 0,
                mrz_res.get("format"),
                json.dumps(mrz_res.get("raw_lines", [])),
                json.dumps(mrz_res.get("parsed_fields", {})),
                json.dumps(mrz_res.get("check_digits", {})),
                1 if mrz_res.get("all_check_digits_valid") else 0,
                json.dumps(mrz_res.get("ocr_cross_check", {})),
                mrz_res.get("note", ""),
            ),
        )

        conn.execute(
            """INSERT INTO ai_predictions(case_id, model_name, model_version, prediction_label, confidence, raw_output_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (case_id, "document_classifier", cls_res.get("model_version", "v1"), doc_cat, float(cls_res.get("confidence", 0.0)), json.dumps(cls_res), now),
        )

        conn.execute(
            """INSERT INTO anomaly_results(case_id, anomaly_score, confidence, suspicious_regions_json, heatmap_path, model_version, limitations)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                case_id,
                float(tamp_res.get("anomaly_score", 0.0)),
                float(tamp_res.get("confidence", 0.0)),
                json.dumps(tamp_res.get("suspicious_regions", [])),
                tamp_res.get("heatmap_path"),
                tamp_res.get("model_version", "v1"),
                tamp_res.get("limitations", ""),
            ),
        )
        conn.commit()
    return case_code


def _load_full_case(case_identifier: str) -> Dict[str, Any]:
    if _mongo is not None:
        c = _mongo.load_full_case(case_identifier)
        if not c:
            raise HTTPException(status_code=404, detail="Verification case not found.")
        return c

    with get_conn() as conn:
        if case_identifier.isdigit():
            c = conn.execute(
                """SELECT vc.*, d.original_filename, d.mime_type, d.file_uuid
                   FROM verification_cases vc JOIN documents d ON vc.document_id = d.id WHERE vc.id = ?""",
                (int(case_identifier),),
            ).fetchone()
        else:
            c = conn.execute(
                """SELECT vc.*, d.original_filename, d.mime_type, d.file_uuid
                   FROM verification_cases vc JOIN documents d ON vc.document_id = d.id WHERE vc.case_code = ?""",
                (case_identifier,),
            ).fetchone()
        if not c:
            raise HTTPException(status_code=404, detail="Verification case not found.")

        cid = c["id"]
        fields = [dict(r) for r in conn.execute("SELECT * FROM extracted_fields WHERE case_id = ?", (cid,)).fetchall()]
        mrz_row = conn.execute("SELECT * FROM mrz_results WHERE case_id = ?", (cid,)).fetchone()
        anom_row = conn.execute("SELECT * FROM anomaly_results WHERE case_id = ?", (cid,)).fetchone()
        reviews = [
            dict(r)
            for r in conn.execute(
                """SELECT r.*, u.full_name as reviewer_name, u.email as reviewer_email
                   FROM officer_reviews r JOIN users u ON r.reviewer_id = u.id
                   WHERE r.case_id = ? ORDER BY r.created_at DESC""",
                (cid,),
            ).fetchall()
        ]
        preds = [dict(r) for r in conn.execute("SELECT * FROM ai_predictions WHERE case_id = ?", (cid,)).fetchall()]

    mrz_dict = {}
    if mrz_row:
        mrz_dict = {
            "applicable": bool(mrz_row["applicable"]),
            "mrz_detected": bool(mrz_row["mrz_detected"]),
            "format": mrz_row["mrz_format"],
            "raw_lines": json.loads(mrz_row["raw_lines_json"] or "[]"),
            "parsed_fields": json.loads(mrz_row["parsed_fields_json"] or "{}"),
            "check_digits": json.loads(mrz_row["check_digits_json"] or "{}"),
            "all_check_digits_valid": bool(mrz_row["all_valid"]),
            "ocr_cross_check": json.loads(mrz_row["ocr_cross_check_json"] or "{}"),
            "note": mrz_row["note"],
        }

    anom_dict = {}
    if anom_row:
        anom_dict = {
            "anomaly_score": anom_row["anomaly_score"],
            "confidence": anom_row["confidence"],
            "suspicious_regions": json.loads(anom_row["suspicious_regions_json"] or "[]"),
            "has_heatmap": bool(anom_row["heatmap_path"] and os.path.exists(anom_row["heatmap_path"])),
            "heatmap_path": anom_row["heatmap_path"],
            "model_version": anom_row["model_version"],
            "limitations": anom_row["limitations"],
        }

    return {
        "id": c["id"],
        "case_code": c["case_code"],
        "file_uuid": c["file_uuid"],
        "original_filename": c["original_filename"],
        "mime_type": c["mime_type"],
        "document_category": c["document_category"],
        "verification_status": c["verification_status"],
        "overall_confidence": c["overall_confidence"],
        "processing_time_ms": c["processing_time_ms"],
        "review_status": c["review_status"],
        "quality": json.loads(c["quality_json"]),
        "consistency_checks": json.loads(c["consistency_json"]),
        "evidence": json.loads(c["evidence_json"]),
        "limitations": c["limitations"],
        "extracted_fields": fields,
        "mrz": mrz_dict,
        "anomaly": anom_dict,
        "ai_predictions": preds,
        "reviews": reviews,
        "created_at": c["created_at"],
        "updated_at": c["updated_at"],
    }


# ---------------- Verification Endpoints ----------------
@app.post("/api/verification/upload")
async def upload_document(
    file: UploadFile = File(...),
    user: Dict = Depends(require_roles("Administrator", "Verification Officer", "Reviewer")),
):
    content = await file.read()
    saved = _save_upload_bytes(content, file.filename or "document.jpg", int(user["sub"]))
    _audit(int(user["sub"]), user["email"], "DOCUMENT_UPLOADED", "DOCUMENT", saved["file_uuid"], f"size={saved['file_size_bytes']}")
    return {"file_uuid": saved["file_uuid"], "original_filename": saved["original_filename"], "mime_type": saved["mime_type"], "file_size_bytes": saved["file_size_bytes"]}


@app.post("/api/verification/process")
def process_document_case(
    req: ProcessRequest,
    user: Dict = Depends(require_roles("Administrator", "Verification Officer", "Reviewer")),
):
    if _mongo is not None:
        doc_row = _mongo.get_document_by_uuid(req.file_uuid)
    else:
        with get_conn() as conn:
            r = conn.execute("SELECT * FROM documents WHERE file_uuid = ?", (req.file_uuid,)).fetchone()
            doc_row = dict(r) if r else None

    if not doc_row:
        raise HTTPException(status_code=404, detail="Uploaded document not found.")

    heatmap_path = str(HEATMAP_DIR / f"{req.file_uuid}_heatmap.png")
    with _pipeline_lock:
        result = _pipeline.process_image_file(doc_row["storage_path"], heatmap_output_path=heatmap_path, apply_perspective=req.apply_perspective)
    case_code = _persist_case(doc_row, result, int(user["sub"]))
    _audit(int(user["sub"]), user["email"], "CASE_PROCESSED", "VERIFICATION_CASE", case_code, f"status={result['verification']['status']}")
    return _load_full_case(case_code)


@app.get("/api/verification/history")
def verification_history(
    search: Optional[str] = None,
    category: Optional[str] = None,
    status_filter: Optional[str] = Query(None, alias="status"),
    page: int = 1,
    page_size: int = 15,
    user: Dict = Depends(get_current_user),
):
    if _mongo is not None:
        return _mongo.list_history(search, category, status_filter, page, page_size)

    clauses = []
    params: List[Any] = []
    if search:
        clauses.append("(vc.case_code LIKE ? OR d.original_filename LIKE ?)")
        params.extend([f"%{search}%", f"%{search}%"])
    if category and category != "ALL":
        clauses.append("vc.document_category = ?")
        params.append(category)
    if status_filter and status_filter != "ALL":
        clauses.append("vc.verification_status = ?")
        params.append(status_filter)

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    offset = max(0, (page - 1) * page_size)
    with get_conn() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM verification_cases vc JOIN documents d ON vc.document_id = d.id {where_sql}", params).fetchone()[0]
        rows = conn.execute(
            f"""SELECT vc.id, vc.case_code, vc.document_category, vc.verification_status, vc.overall_confidence,
                       vc.processing_time_ms, vc.review_status, vc.created_at, d.original_filename
                FROM verification_cases vc JOIN documents d ON vc.document_id = d.id
                {where_sql} ORDER BY vc.created_at DESC LIMIT ? OFFSET ?""",
            params + [page_size, offset],
        ).fetchall()
    return {"total": total, "page": page, "page_size": page_size, "items": [dict(r) for r in rows]}


@app.get("/api/verification/{case_id}")
def get_verification_case(case_id: str, user: Dict = Depends(get_current_user)):
    return _load_full_case(case_id)


@app.post("/api/verification/{case_id}/review")
def submit_officer_review(
    case_id: str,
    req: ReviewRequest,
    user: Dict = Depends(require_roles("Administrator", "Verification Officer", "Reviewer")),
):
    uid = int(user["sub"])
    if _mongo is not None:
        updated = _mongo.submit_review(case_id, uid, user["full_name"], user["email"], req.decision, req.notes, req.field_corrections)
        if not updated:
            raise HTTPException(status_code=404, detail="Verification case not found.")
        _audit(uid, user["email"], "OFFICER_REVIEW_RECORDED", "VERIFICATION_CASE", updated["case_code"], f"decision={req.decision}")
        return updated

    case = _load_full_case(case_id)
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        for fname, new_val in req.field_corrections.items():
            conn.execute(
                """UPDATE extracted_fields SET corrected_value = ?, is_corrected = 1, corrected_by = ?, updated_at = ?
                   WHERE case_id = ? AND field_name = ?""",
                (new_val, uid, now, case["id"], fname),
            )
        conn.execute(
            """INSERT INTO officer_reviews(case_id, reviewer_id, decision, notes, corrections_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (case["id"], uid, req.decision, req.notes, json.dumps(req.field_corrections), now),
        )
        conn.execute("UPDATE verification_cases SET review_status = ?, updated_at = ? WHERE id = ?", (req.decision, now, case["id"]))
        conn.commit()
    _audit(uid, user["email"], "OFFICER_REVIEW_RECORDED", "VERIFICATION_CASE", case["case_code"], f"decision={req.decision}")
    return _load_full_case(case["case_code"])


@app.get("/api/verification/{case_id}/heatmap")
def get_case_heatmap(case_id: str, user: Dict = Depends(get_current_user)):
    case = _load_full_case(case_id)
    hp = (case.get("anomaly") or {}).get("heatmap_path")
    if not hp or not os.path.exists(hp):
        raise HTTPException(status_code=404, detail="Heatmap not available for this case.")
    return FileResponse(hp, media_type="image/png")


@app.get("/api/verification/{case_id}/document")
def get_case_document_image(case_id: str, user: Dict = Depends(get_current_user)):
    case = _load_full_case(case_id)
    if _mongo is not None:
        doc = _mongo.get_document_by_uuid(case["file_uuid"])
    else:
        with get_conn() as conn:
            r = conn.execute("SELECT storage_path, mime_type FROM documents WHERE file_uuid = ?", (case["file_uuid"],)).fetchone()
            doc = dict(r) if r else None
    if not doc or not os.path.exists(doc["storage_path"]):
        raise HTTPException(status_code=404, detail="Stored document not found.")
    return FileResponse(doc["storage_path"], media_type=doc["mime_type"])


# ---------------- Standalone AI Micro-Endpoints ----------------
async def _decode_upload_to_cv2(file: UploadFile) -> np.ndarray:
    content = await file.read()
    validate_file_signature(content, file.filename or "img.jpg")
    arr = np.frombuffer(content, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image bytes.")
    return img


@app.post("/api/classification/predict")
async def predict_classification(file: UploadFile = File(...), user: Dict = Depends(get_current_user)):
    img = await _decode_upload_to_cv2(file)
    prep = preprocess_document(img)
    raw = _pipeline.ocr.extract_raw(prep.enhanced)
    return _pipeline.classifier.predict(prep.original, raw_ocr_text=raw.get("raw_text", ""))


@app.post("/api/ocr/extract")
async def extract_ocr(file: UploadFile = File(...), document_type: str = Form("PASSPORT"), user: Dict = Depends(get_current_user)):
    img = await _decode_upload_to_cv2(file)
    prep = preprocess_document(img)
    raw = _pipeline.ocr.extract_raw(prep.enhanced)
    return _pipeline.ocr.parse_fields(raw, document_type=document_type)


@app.post("/api/mrz/parse")
async def parse_mrz_endpoint(file: UploadFile = File(...), user: Dict = Depends(get_current_user)):
    img = await _decode_upload_to_cv2(file)
    return parse_and_validate_mrz(img)


@app.post("/api/tampering/analyze")
async def analyze_tampering(file: UploadFile = File(...), user: Dict = Depends(get_current_user)):
    img = await _decode_upload_to_cv2(file)
    return _pipeline.tampering.analyze(img)


# ---------------- Dashboard & Analytics ----------------
@app.get("/api/dashboard/summary")
def dashboard_summary(user: Dict = Depends(get_current_user)):
    if _mongo is not None:
        return _mongo.dashboard_summary()

    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) FROM verification_cases").fetchone()[0]
        awaiting = conn.execute("SELECT COUNT(*) FROM verification_cases WHERE review_status = 'PENDING'").fetchone()[0]
        completed = conn.execute("SELECT COUNT(*) FROM verification_cases WHERE review_status != 'PENDING'").fetchone()[0]
        errors = conn.execute("SELECT COUNT(*) FROM verification_cases WHERE verification_status = 'PROCESSING ERROR'").fetchone()[0]
        avg_ms_row = conn.execute("SELECT AVG(processing_time_ms) FROM verification_cases").fetchone()[0]
        cat_rows = conn.execute("SELECT document_category as name, COUNT(*) as value FROM verification_cases GROUP BY document_category").fetchall()
        status_rows = conn.execute("SELECT verification_status as name, COUNT(*) as value FROM verification_cases GROUP BY verification_status").fetchall()
        daily_rows = conn.execute("SELECT substr(created_at, 1, 10) as date, COUNT(*) as count FROM verification_cases GROUP BY substr(created_at, 1, 10) ORDER BY date DESC LIMIT 14").fetchall()
        recent = conn.execute(
            """SELECT vc.case_code, vc.document_category, vc.verification_status, vc.review_status,
                      vc.overall_confidence, vc.processing_time_ms, vc.created_at, d.original_filename
               FROM verification_cases vc JOIN documents d ON vc.document_id = d.id ORDER BY vc.created_at DESC LIMIT 8"""
        ).fetchall()
    return {
        "total_processed": total,
        "awaiting_review": awaiting,
        "completed_screenings": completed,
        "processing_errors": errors,
        "avg_processing_time_ms": round(float(avg_ms_row or 0.0), 2),
        "category_distribution": [dict(r) for r in cat_rows],
        "status_distribution": [dict(r) for r in status_rows],
        "daily_activity": list(reversed([dict(r) for r in daily_rows])),
        "recent_cases": [dict(r) for r in recent],
    }


@app.get("/api/dashboard/analytics")
def dashboard_analytics(user: Dict = Depends(get_current_user)):
    eval_path = Path("reports/evaluation_summary.json")
    eval_data = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    return {"live_volume": dashboard_summary(user), "held_out_evaluation": eval_data}


# ---------------- PDF Reports ----------------
@app.get("/api/reports/{case_id}/pdf")
def download_pdf_report(case_id: str, user: Dict = Depends(get_current_user)):
    case = _load_full_case(case_id)
    pdf_path = str(PDF_DIR / f"{case['case_code']}_report.pdf")
    generate_verification_pdf(case, pdf_path)
    _audit(int(user["sub"]), user["email"], "PDF_REPORT_DOWNLOADED", "REPORT", case["case_code"])
    return FileResponse(pdf_path, media_type="application/pdf", filename=f"{case['case_code']}_IDSecure_Report.pdf")


# ---------------- Admin Panel ----------------
@app.get("/api/admin/users")
def list_users(user: Dict = Depends(require_roles("Administrator"))):
    if _mongo is not None:
        return {"users": _mongo.list_users()}
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT u.id, u.email, u.full_name, u.is_active, u.created_at, r.name as role
               FROM users u JOIN roles r ON u.role_id = r.id ORDER BY u.id ASC"""
        ).fetchall()
    return {"users": [dict(r) for r in rows]}


@app.post("/api/admin/users")
def create_user(req: CreateUserRequest, user: Dict = Depends(require_roles("Administrator"))):
    if _mongo is not None:
        try:
            created = _mongo.create_user(req.email, req.full_name, req.password, req.role)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        _audit(int(user["sub"]), user["email"], "USER_CREATED", "USER", str(created["id"]), f"role={req.role}")
        return created

    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        role_row = conn.execute("SELECT id FROM roles WHERE name = ?", (req.role,)).fetchone()
        if not role_row:
            raise HTTPException(status_code=400, detail=f"Unknown role '{req.role}'.")
        if conn.execute("SELECT id FROM users WHERE email = ?", (req.email.strip().lower(),)).fetchone():
            raise HTTPException(status_code=400, detail="Email already registered.")
        cur = conn.execute(
            "INSERT INTO users(email, full_name, password_hash, role_id, is_active, created_at) VALUES (?, ?, ?, ?, 1, ?)",
            (req.email.strip().lower(), req.full_name, hash_password(req.password), role_row["id"], now),
        )
        conn.commit()
        new_id = cur.lastrowid
    _audit(int(user["sub"]), user["email"], "USER_CREATED", "USER", str(new_id), f"role={req.role}")
    return {"id": new_id, "email": req.email.strip().lower(), "full_name": req.full_name, "role": req.role, "is_active": True}


@app.put("/api/admin/users/{user_id}")
def update_user(user_id: int, req: UpdateUserRequest, user: Dict = Depends(require_roles("Administrator"))):
    if _mongo is not None:
        try:
            ok = _mongo.update_user(user_id, req.full_name, req.role, req.is_active)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if not ok:
            raise HTTPException(status_code=404, detail="User not found.")
        _audit(int(user["sub"]), user["email"], "USER_UPDATED", "USER", str(user_id))
        return {"status": "updated", "user_id": user_id}

    with get_conn() as conn:
        if not conn.execute("SELECT id FROM users WHERE id = ?", (user_id,)).fetchone():
            raise HTTPException(status_code=404, detail="User not found.")
        if req.full_name is not None:
            conn.execute("UPDATE users SET full_name = ? WHERE id = ?", (req.full_name, user_id))
        if req.role is not None:
            role_row = conn.execute("SELECT id FROM roles WHERE name = ?", (req.role,)).fetchone()
            if not role_row:
                raise HTTPException(status_code=400, detail=f"Unknown role '{req.role}'.")
            conn.execute("UPDATE users SET role_id = ? WHERE id = ?", (role_row["id"], user_id))
        if req.is_active is not None:
            conn.execute("UPDATE users SET is_active = ? WHERE id = ?", (1 if req.is_active else 0, user_id))
        conn.commit()
    _audit(int(user["sub"]), user["email"], "USER_UPDATED", "USER", str(user_id))
    return {"status": "updated", "user_id": user_id}


@app.get("/api/admin/audit-logs")
def get_audit_logs(limit: int = 100, user: Dict = Depends(require_roles("Administrator"))):
    if _mongo is not None:
        return _mongo.get_audit_logs(limit)
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        ret_row = conn.execute("SELECT value FROM system_settings WHERE key = 'retention_days'").fetchone()
    return {"logs": [dict(r) for r in rows], "retention_days": int(ret_row["value"]) if ret_row else 90}


@app.put("/api/admin/settings")
def update_retention_settings(req: RetentionRequest, user: Dict = Depends(require_roles("Administrator"))):
    if _mongo is not None:
        _mongo.update_retention(req.retention_days)
    else:
        now = datetime.now(timezone.utc).isoformat()
        with get_conn() as conn:
            conn.execute("INSERT OR REPLACE INTO system_settings(key, value, updated_at) VALUES ('retention_days', ?, ?)", (str(req.retention_days), now))
            conn.commit()
    _audit(int(user["sub"]), user["email"], "SETTINGS_UPDATED", "SYSTEM_SETTING", "retention_days", f"days={req.retention_days}")
    return {"retention_days": req.retention_days}


# ---------------- Model Monitoring ----------------
@app.get("/api/models")
def list_models(user: Dict = Depends(get_current_user)):
    if _mongo is not None:
        return _mongo.get_models_and_datasets()
    with get_conn() as conn:
        models = [dict(r) for r in conn.execute("SELECT * FROM model_versions ORDER BY id ASC").fetchall()]
        datasets = [dict(r) for r in conn.execute("SELECT * FROM dataset_versions ORDER BY id DESC").fetchall()]
    return {"models": models, "datasets": datasets}


@app.get("/api/models/metrics")
def model_metrics(user: Dict = Depends(get_current_user)):
    eval_path = Path("reports/evaluation_summary.json")
    return json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {"note": "Run training/generate_metrics.py"}
