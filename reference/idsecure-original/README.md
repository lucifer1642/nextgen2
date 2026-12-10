# IDSecure AI
**Intelligent Document Screening. Explainable Verification. Secure Decisions.**

IDSecure AI is an academic prototype for exploring AI-assisted identity-document screening workflows used in authorized verification centres, immigration counters, and government offices.

> **Important Disclaimer:** IDSecure AI is a **decision-support tool**, not an official identity authority. Image analysis and ICAO Doc 9303 MRZ check-digit validation do not prove citizenship, legal identity, or government database validity. It does not connect to UIDAI, NSDL, or Passport Seva databases. All screening outcomes require human officer review.

---

## Project Architecture
- **Frontend (`frontend/`)**: Next.js 14, React, TypeScript, Tailwind CSS, Lucide Icons, Recharts, React Hook Form + Zod (Indian Government Portal theme).
- **Backend (`backend/`)**: FastAPI, Pydantic, PyMongo (**MongoDB** primary database with 14 collections + automatic SQLite fallback for offline tests), ReportLab PDF verification reports, PBKDF2 + HMAC-JWT authentication, RBAC, magic-byte validation for JPG, PNG, WEBP, and PDF uploads, and DPDP-aligned audit logging.
- **AI Engine (`ai_engine/`)**:
  - **Model A (`classification/`)**: ViT / Swin Transformer loader + calibrated OCR/visual classifier.
  - **Model B (`ocr/`)**: OpenCV preprocessing (CLAHE, bilateral denoise, perspective warp, blur/exposure checks) + PaddleOCR / Tesseract OCR + structured Indian ID field extractor.
  - **Model C (`mrz/`)**: Dedicated ICAO Doc 9303 TD1/TD2/TD3 Passport MRZ locator, parser, check-digit validator, and OCR cross-checker (never applied to Aadhaar/PAN/DL/Voter ID).
  - **Model D (`tampering/`)**: Error Level Analysis (ELA) + high-pass noise residual forensics + suspicious region localization & heatmap overlay + EfficientNet-B0 training support.
  - **Model E (`verification/`)**: Explainable decision-support engine outputting `REVIEW READY`, `MANUAL REVIEW REQUIRED`, `INSUFFICIENT IMAGE QUALITY`, `UNSUPPORTED DOCUMENT`, or `PROCESSING ERROR`.
- **Dataset & Training (`dataset/`, `training/`)**: Automated dataset inspection, perceptual-hash deduplication, leak-free 70/15/15 splitting, synthetic Indian ID generator, HuggingFace/Kaggle downloader, and GPU/Colab training scripts.

---

## Local Setup on Windows (VS Code — No Docker Required)

### 1. Prerequisites
- **Python 3.11+**
- **Node.js 18+** and npm
- **MongoDB Community Server** (running locally on `mongodb://localhost:27017`) OR a free **MongoDB Atlas** URI in `.env`
- **[Tesseract OCR for Windows](https://github.com/UB-Mannheim/tesseract/wiki)** (add installation folder to Windows `PATH`)
- Optional for PDF uploads: **Poppler for Windows** (`pdftoppm` on `PATH`)

### 2. Quick Start (Double-Click or VS Code Terminal)
You can run the two provided Windows scripts in separate terminals:
- `scripts\start_backend.bat` (installs Python dependencies & starts FastAPI on `http://localhost:8000`)
- `scripts\start_frontend.bat` (installs Node dependencies & starts Next.js on `http://localhost:3000`)

Or run manually in VS Code:

**Terminal 1 — Backend (FastAPI + MongoDB):**
```bash
cd idsecure-ai
python -m venv .venv
.venv\Scripts\activate
pip install -r backend/requirements.txt
copy .env.example .env
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```
API documentation: `http://localhost:8000/docs`

**Terminal 2 — Frontend (Next.js UI):**
```bash
cd idsecure-ai/frontend
npm install
copy ..\.env.example .env.local
npm run dev
```
Open **`http://localhost:3000/login`** in your browser.

### 3. Demo Academic Accounts (Seeded Automatically in MongoDB)
| Role | Email | Password |
| :--- | :--- | :--- |
| Administrator | `admin@idsecure.gov.in` | `IdSecure@2026` |
| Verification Officer | `officer@idsecure.gov.in` | `IdSecure@2026` |
| Reviewer | `reviewer@idsecure.gov.in` | `IdSecure@2026` |

---

## Dataset Inspection & GPU Training (Google Colab / Local)
1. Download the 5 public datasets (`indiapii-bench`, `indic-synthetic-profiles`, `indian-passports`, `indian-driving-license-dataset`, `doctamper`):
   ```bash
   python dataset/download_hf_kaggle.py
   ```
2. Inspect and split datasets without leakage:
   ```bash
   python dataset/inspect_datasets.py
   python dataset/prepare_datasets.py
   ```
3. Train ViT Document Classifier & EfficientNet Tampering Detector:
   ```bash
   python training/train_document_classifier.py --epochs 10 --batch-size 16
   python training/train_tampering_detector.py --epochs 10
   python training/generate_metrics.py
   ```

## Running Automated End-to-End Tests
```bash
python backend/tests/test_end_to_end.py
```
