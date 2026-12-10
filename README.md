# NextGen ID Screening (IDSecure AI)

Document fraud screening: forged characters, photo tampering, MRZ rules, face match and a fusion
decision. All inference runs on CPU.

## Layout
```
nextgen2/
├── nextgen.py            backend: all models, training, API (single file)
├── start_backend.bat     python nextgen.py serve  -> http://127.0.0.1:8000
├── start_frontend.bat    next start (production) -> http://localhost:3001
├── frontend/             Next.js UI (IDSecure AI)
├── models/
│   ├── fcd_yolo/         M1 YOLO26s forged-character detector fcd-v2 (trained on Kaggle GPU)
│   ├── vit_casia2/       M2 ViT-B/16 photo-splice detector, CASIA 2.0 (Kaggle GPU)
│   ├── portrait_tamper/  M2 stage 2 portrait photo-swap detector (trained on CPU)
│   ├── text_tamper/      M3 text-field tamper classifier (trained on CPU)
│   ├── deepfake/         pretrained deepfake ViT (ONNX), threshold calibrated on LFW
│   ├── face/             M4 SCRFD + ArcFace (buffalo_l) + LFW-calibrated threshold
│   └── fusion/           M5 LightGBM fusion + calibrator + operating points
├── reference/            original notebook, extracted notebook code, original IDSecure backend
├── data/                 LFW + generated portrait crops (training data)
└── storage/              uploads, annotated images, PDF reports, store.json (cases/users/audit)
```

## Run (Windows, fresh clone)
Needs only **Python 3.11** (with "Add to PATH") and **Node.js 18+**. Then double-click **`start.bat`**.
The first run installs the Python and UI packages, downloads the model weights (~1 GB, from this
repo's `models-v1` release), builds the UI, starts both servers and opens **http://localhost:3001**
by itself (15-25 minutes, mostly download). Later runs take about 20 seconds. `stop.bat` stops both.
The training datasets (`data/`, LFW, ~450 MB) are **not** needed to run or evaluate the app.

Manual equivalent:
```
pip install -r requirements.txt
python scripts/fetch_models.py   # downloads only the missing ONNX weights
start_backend.bat          (or: python nextgen.py serve)
start_frontend.bat         (first run installs node packages)
```
The UI forwards `/api/*` to the backend (see frontend/next.config.mjs), so localhost:3001 is the
one URL for everything.

Open http://localhost:3001. Demo logins (password `IdSecure@2026`):
`officer@idsecure.gov.in`, `reviewer@idsecure.gov.in`, `admin@idsecure.gov.in`.

Workflow: the officer screens a document (Draft) and submits it with a recommendation (Awaiting
reviewer). The reviewer approves, rejects, or returns it with a note; a returned case goes back to the
officer's desk to fix and resubmit. Officers see only their own cases; reviewers and admins see all.
The administrator can act in either role and also manages users and the audit log. Each role has its
own dashboard. Everything is stored in `storage/store.json` (no separate database).

## Deploy (Vercel UI + Hugging Face backend)
Vercel hosts only the UI: the backend needs ~1 GB of models and ~2 GB RAM, more than a Vercel
function allows, so it runs as a Docker Space on Hugging Face (free, 16 GB RAM). The UI forwards
`/api/*` to it.

* Model weights are not in git. `scripts/fetch_models.py` downloads the project's own models from
  the GitHub release `models-v1` and the face models (InsightFace buffalo_l, non-commercial licence)
  from InsightFace's own release. The forged-character detector is the asset `fcd_yolo_v2.onnx`
  (`fcd_yolo.onnx` in the same release is the older v1).
* `.github/workflows/deploy-backend.yml` creates/updates the Space `<hf-user>/nextgen2-api` on every
  push to `main` (needs the repository secret `HF_TOKEN`).
* On Vercel set Root Directory `frontend` and the environment variable
  `BACKEND_URL=https://<hf-user>-nextgen2-api.hf.space`.

Own server instead: `docker compose up -d --build`, then open `http://<server>:3001`.

Notes: the free Space sleeps after 48 h without visits (first request wakes it, ~1–2 min), and its
disk resets on restart, so cases and uploads are not kept. Demo passwords are public: change them on
the Admin page of a public deployment.

## Training commands (CPU)
```
python nextgen.py calibrate-face     # LFW pairs -> face threshold at 0.1% FAR
python nextgen.py train-portrait     # portrait photo-swap detector
python nextgen.py train-text         # text-field tamper classifier
python nextgen.py train-fusion       # LightGBM fusion on screening composites
```
Each writes weights, ONNX, metrics.json, model_card.json and plots under models/<name>/.

Results, limitations and the status against the plan are in PLAN.md.

## Demo cases
`demo_samples/` has one generated document + selfie per scenario (genuine, impostor, photo_swap,
mrz_tamper, printed_tamper), built from held-out LFW test identities. Upload a document and its selfie on
the Verify page.
