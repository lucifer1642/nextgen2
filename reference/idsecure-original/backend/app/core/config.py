import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", str(BASE_DIR / "storage")))
UPLOAD_DIR = STORAGE_DIR / "uploads"
HEATMAP_DIR = STORAGE_DIR / "heatmaps"
PDF_DIR = STORAGE_DIR / "pdfs"

SECRET_KEY = os.getenv("SECRET_KEY", "idsecure-ai-academic-dev-secret-change-in-prod-2026")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "480"))

DB_BACKEND = os.getenv("DB_BACKEND", "mongodb")
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/idsecure_ai")
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "idsecure_ai")
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'idsecure_ai.db'}")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "90"))

for d in (UPLOAD_DIR, HEATMAP_DIR, PDF_DIR):
    d.mkdir(parents=True, exist_ok=True)
