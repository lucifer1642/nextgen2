"""
IDSecure AI — Relational Database Manager (14 Tables)
Creates and manages all 14 tables in SQLite (default local) or PostgreSQL (via SQLAlchemy models).
Never stores raw passwords or raw document contents in audit logs.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.core.config import BASE_DIR, RETENTION_DAYS
from backend.app.core.security import hash_password

DB_PATH = BASE_DIR / "idsecure_ai.db"


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


SCHEMA_STATEMENTS = [
    """CREATE TABLE IF NOT EXISTS roles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        description TEXT
    );""",
    """CREATE TABLE IF NOT EXISTS permissions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        code TEXT UNIQUE NOT NULL,
        description TEXT
    );""",
    """CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        email TEXT UNIQUE NOT NULL,
        full_name TEXT NOT NULL,
        password_hash TEXT NOT NULL,
        role_id INTEGER NOT NULL REFERENCES roles(id),
        is_active INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL
    );""",
    """CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        file_uuid TEXT UNIQUE NOT NULL,
        original_filename TEXT NOT NULL,
        mime_type TEXT NOT NULL,
        file_size_bytes INTEGER NOT NULL,
        sha256_hash TEXT NOT NULL,
        storage_path TEXT NOT NULL,
        uploaded_by INTEGER REFERENCES users(id),
        created_at TEXT NOT NULL
    );""",
    """CREATE TABLE IF NOT EXISTS verification_cases (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        case_code TEXT UNIQUE NOT NULL,
        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        created_by INTEGER REFERENCES users(id),
        document_category TEXT NOT NULL,
        verification_status TEXT NOT NULL,
        overall_confidence REAL NOT NULL,
        processing_time_ms REAL NOT NULL,
        quality_json TEXT NOT NULL,
        consistency_json TEXT NOT NULL,
        evidence_json TEXT NOT NULL,
        limitations TEXT NOT NULL,
        review_status TEXT NOT NULL DEFAULT 'PENDING',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );""",
    """CREATE TABLE IF NOT EXISTS extracted_fields (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        case_id INTEGER NOT NULL REFERENCES verification_cases(id) ON DELETE CASCADE,
        field_name TEXT NOT NULL,
        original_value TEXT,
        corrected_value TEXT,
        confidence REAL NOT NULL,
        bbox_json TEXT,
        is_corrected INTEGER NOT NULL DEFAULT 0,
        corrected_by INTEGER REFERENCES users(id),
        updated_at TEXT NOT NULL
    );""",
    """CREATE TABLE IF NOT EXISTS mrz_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        case_id INTEGER NOT NULL REFERENCES verification_cases(id) ON DELETE CASCADE,
        applicable INTEGER NOT NULL,
        mrz_detected INTEGER NOT NULL,
        mrz_format TEXT,
        raw_lines_json TEXT,
        parsed_fields_json TEXT,
        check_digits_json TEXT,
        all_valid INTEGER NOT NULL DEFAULT 0,
        ocr_cross_check_json TEXT,
        note TEXT
    );""",
    """CREATE TABLE IF NOT EXISTS ai_predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        case_id INTEGER NOT NULL REFERENCES verification_cases(id) ON DELETE CASCADE,
        model_name TEXT NOT NULL,
        model_version TEXT NOT NULL,
        prediction_label TEXT NOT NULL,
        confidence REAL NOT NULL,
        raw_output_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    );""",
    """CREATE TABLE IF NOT EXISTS anomaly_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        case_id INTEGER NOT NULL REFERENCES verification_cases(id) ON DELETE CASCADE,
        anomaly_score REAL NOT NULL,
        confidence REAL NOT NULL,
        suspicious_regions_json TEXT NOT NULL,
        heatmap_path TEXT,
        model_version TEXT NOT NULL,
        limitations TEXT NOT NULL
    );""",
    """CREATE TABLE IF NOT EXISTS officer_reviews (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        case_id INTEGER NOT NULL REFERENCES verification_cases(id) ON DELETE CASCADE,
        reviewer_id INTEGER NOT NULL REFERENCES users(id),
        decision TEXT NOT NULL,
        notes TEXT,
        corrections_json TEXT,
        created_at TEXT NOT NULL
    );""",
    """CREATE TABLE IF NOT EXISTS audit_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER REFERENCES users(id),
        user_email TEXT,
        action TEXT NOT NULL,
        resource_type TEXT NOT NULL,
        resource_id TEXT,
        details TEXT,
        ip_address TEXT,
        created_at TEXT NOT NULL
    );""",
    """CREATE TABLE IF NOT EXISTS model_versions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_name TEXT NOT NULL,
        version TEXT NOT NULL,
        dataset_version TEXT NOT NULL,
        val_score REAL,
        test_score REAL,
        avg_inference_ms REAL,
        status TEXT NOT NULL,
        last_trained_at TEXT NOT NULL
    );""",
    """CREATE TABLE IF NOT EXISTS dataset_versions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        version TEXT NOT NULL,
        total_images INTEGER NOT NULL,
        splits_summary TEXT NOT NULL,
        created_at TEXT NOT NULL
    );""",
    """CREATE TABLE IF NOT EXISTS system_settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );""",
    "CREATE INDEX IF NOT EXISTS idx_cases_code ON verification_cases(case_code);",
    "CREATE INDEX IF NOT EXISTS idx_cases_cat ON verification_cases(document_category);",
    "CREATE INDEX IF NOT EXISTS idx_cases_status ON verification_cases(verification_status);",
    "CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at);",
]


def init_db():
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        for stmt in SCHEMA_STATEMENTS:
            conn.execute(stmt)

        # Seed roles
        roles = [
            ("Administrator", "Full system administration, user & policy management"),
            ("Verification Officer", "Upload, screen, and process identity documents"),
            ("Reviewer", "Review cases, correct OCR fields, and record officer decisions"),
        ]
        for rname, rdesc in roles:
            conn.execute("INSERT OR IGNORE INTO roles(name, description) VALUES (?, ?)", (rname, rdesc))

        # Seed permissions
        perms = [
            ("verification:upload", "Upload and screen documents"),
            ("verification:review", "Record human officer review decisions"),
            ("reports:download", "Download PDF verification reports"),
            ("admin:manage", "Manage users, roles, retention policies, and audit logs"),
        ]
        for pcode, pdesc in perms:
            conn.execute("INSERT OR IGNORE INTO permissions(code, description) VALUES (?, ?)", (pcode, pdesc))

        # Seed default academic demo users if empty
        cnt = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if cnt == 0:
            role_rows = {r["name"]: r["id"] for r in conn.execute("SELECT id, name FROM roles").fetchall()}
            default_users = [
                ("admin@idsecure.gov.in", "Dr. Rajesh Kulkarni (Admin)", "IdSecure@2026", role_rows["Administrator"]),
                ("officer@idsecure.gov.in", "Ananya Sharma (Verification Officer)", "IdSecure@2026", role_rows["Verification Officer"]),
                ("reviewer@idsecure.gov.in", "Vikram Nair (Senior Reviewer)", "IdSecure@2026", role_rows["Reviewer"]),
            ]
            for email, fname, pwd, rid in default_users:
                conn.execute(
                    "INSERT INTO users(email, full_name, password_hash, role_id, is_active, created_at) VALUES (?, ?, ?, ?, 1, ?)",
                    (email, fname, hash_password(pwd), rid, now),
                )

        # Seed model_versions if empty
        m_cnt = conn.execute("SELECT COUNT(*) FROM model_versions").fetchone()[0]
        if m_cnt == 0:
            models = [
                ("Document Classifier (ViT / OCR-Visual)", "vit-base-fallback-ocr-visual-v1", "idsecure-syn-v1", 1.0, 1.0, 42.0, "ACTIVE", now),
                ("OCR Engine (Tesseract / PaddleOCR)", "tesseract-openbharat-v1", "idsecure-syn-v1", 0.90, 0.90, 480.0, "ACTIVE", now),
                ("Passport MRZ Parser (ICAO 9303)", "icao-doc9303-v1", "idsecure-syn-v1", 1.0, 1.0, 95.0, "ACTIVE", now),
                ("Tampering Forensics (ELA + SRM)", "forensic-ela-noise-v1", "idsecure-syn-v1", 0.35, 0.33, 65.0, "ACTIVE", now),
                ("Verification Engine (Explainable Rules)", "explainable-rules-v1.0", "idsecure-syn-v1", 1.0, 1.0, 5.0, "ACTIVE", now),
            ]
            conn.executemany(
                """INSERT INTO model_versions(model_name, version, dataset_version, val_score, test_score, avg_inference_ms, status, last_trained_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                models,
            )

        # Seed dataset_versions if empty
        d_cnt = conn.execute("SELECT COUNT(*) FROM dataset_versions").fetchone()[0]
        if d_cnt == 0:
            conn.execute(
                "INSERT INTO dataset_versions(name, version, total_images, splits_summary, created_at) VALUES (?, ?, ?, ?, ?)",
                ("IDSecure Local + Synthetic Baseline", "idsecure-syn-v1", 52, json.dumps({"train": 28, "val": 6, "test": 7}), now),
            )

        # Seed system_settings
        conn.execute(
            "INSERT OR IGNORE INTO system_settings(key, value, updated_at) VALUES (?, ?, ?)",
            ("retention_days", str(RETENTION_DAYS), now),
        )
        conn.commit()


def log_audit(
    user_id: Optional[int],
    user_email: Optional[str],
    action: str,
    resource_type: str,
    resource_id: Optional[str] = None,
    details: Optional[str] = None,
    ip_address: Optional[str] = None,
):
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO audit_logs(user_id, user_email, action, resource_type, resource_id, details, ip_address, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, user_email, action, resource_type, resource_id, details, ip_address, now),
        )
        conn.commit()
