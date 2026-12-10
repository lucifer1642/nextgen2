# NextGen ID Screening: status and plan (CPU only, deadline tomorrow)

## Project layout
```
nextgen2/
├── nextgen.py                 ← the single runtime file: all modules + API + CLI
├── requirements.txt
├── PLAN.md                    ← this file
├── models/
│   ├── fcd_yolo/              M1 weights, config, results (trained on Kaggle GPU)
│   ├── vit_casia2/            M2 weights, config, results (trained on Kaggle GPU)
│   ├── portrait_tamper/       M2 stage 2 (trained on CPU)
│   ├── text_tamper/           M3 text-field classifier (trained on CPU)
│   ├── deepfake/              pretrained deepfake ViT (ONNX)
│   ├── face/                  M4: buffalo_l ONNX + LFW-calibrated threshold
│   └── fusion/                M5 LightGBM + calibrator + operating points
├── reference/
│   ├── nextgen_id_screening_colab.ipynb   original notebook
│   └── notebook_code.py                   all code cells extracted (training code for the report)
└── data/lfw/                  LFW images + dev pair lists (for face calibration)
```

## Run
```
pip install -r requirements.txt
python nextgen.py selftest
python nextgen.py serve --port 8000          # front end calls http://127.0.0.1:8000
python nextgen.py screen doc.jpg selfie.jpg --out annotated.jpg
```

## Status against the plan

All numbers below are real results on held-out test data, read from each model's `results/metrics.json`.

| # | Plan item | Status | Result (held-out test) | Where |
|---|---|---|---|---|
| M1 | YOLO26s forged-character detector, country split, ONNX | ✅ trained on Kaggle GPU (weak) | mAP50 0.09 | models/fcd_yolo |
| M2 | ViT-B/16 stage 1 on CASIA 2.0, source-image split, ONNX | ✅ trained on Kaggle GPU | AUC 0.946 | models/vit_casia2 |
| M2 | Stage 2: portrait photo-swap (seamlessClone on LFW faces, identity split) | ✅ trained on CPU (ResNet-18, 8 epochs) | AUC 0.944, acc 87.2%, TPR 84.4% @ 10% FPR | models/portrait_tamper |
| M3 | OCR (RapidOCR) + ICAO 9303 check digits + printed-vs-MRZ | ✅ rules, no training needed | — | nextgen.py §5 |
| M3 | Text-field tamper classifier (synthetic FCD-style re-printed characters) | ✅ trained on CPU (ResNet-18, 8 epochs) | AUC 0.868, acc 78.2% | models/text_tamper |
| M4 | SCRFD + ArcFace, threshold at 0.1% FAR on LFW dev, degraded portraits | ✅ calibrated on CPU (LFW DevTrain impostors, DevTest 400 pairs) | threshold 0.204; degraded: AUC 0.980, TAR 95.6% at 0.1% FAR, observed FAR 0/195; accuracy 97.8% | models/face |
| M4 | Liveness (MediaPipe blink + head turn) | ⏳ not in the UI; API accepts `liveness_pass` | — | — |
| M4 | Deepfake check on selfie | ✅ pretrained ViT (Hugging Face, Apache-2.0), threshold calibrated on real LFW faces | threshold 0.891 (p99 of real faces) | models/deepfake |
| M5 | LightGBM fusion on generated composites, Platt calibration, 5-fold CV | ✅ trained on CPU (200 train / 100 test composites) | AUC 0.960 (CV 0.940); review: TPR 88.2% / FPR 4.1%; reject: TPR 60.8% / FPR 2.0% | models/fusion |
| — | `screen()` + API + IDSecure front end | ✅ done, tested, production build passes | — | nextgen.py §7, §9; frontend/ |

Fusion detection rate by scenario at the review threshold: impostor 100%, MRZ tamper 100%,
printed-text tamper 78%, photo swap 69%, genuine flagged 4.1%.

Ablation (test AUC with one module removed, full = 0.960): no face 0.796, no MRZ rules 0.790,
no photo models 0.952, no YOLO 0.960, no text classifier 0.966.

## Why some items are limited
No GPU. The two GPU models (M1, M2 stage 1) come from Kaggle. Everything trained here uses small
pretrained CNNs (ResNet-18, partly frozen) and small datasets so it fits on a laptop CPU.

## Known problems to state in the report
1. **M1 visa labels were probably empty in the Kaggle run.** The manifest marks all 11,996
   visas label 0 (no boxes), but the Colab audit parsed 65,978 forged-character boxes on
   them. This likely explains the low mAP50. The ablation agrees: removing YOLO does not
   change fusion AUC. Fix: retrain with the Colab parser (cell 5); needs a GPU.
2. Tampering for the portrait, text and fusion models is generated (seamlessClone face swaps,
   re-printed characters, generated TD3 documents), not real criminal forgeries. Results on
   real documents will be lower.
3. The text-tamper classifier does not help the fusion on this test set (AUC 0.966 without it
   vs 0.960 with it); its signal overlaps with the MRZ rules.
4. The deepfake detector is not reliable on our data: it scores 82% of real LFW faces above 0.5.
   Its threshold was raised to 0.891 (99th percentile of real faces) so it rarely fires on
   genuine selfies; treat it as a weak signal.
5. Fusion test set is small (100 composites); expect a few points of variation.
6. Liveness is not implemented in the UI.
7. buffalo_l weights are for non-commercial research use; YOLO weights are AGPL-3.0.

## Optional if time allows (needs a Kaggle token, kaggle.json)
- Download FCD and run `screen` on ~100 USA test documents to report end-to-end numbers.
- Overnight CPU fine-tune of M1 from best.pt at 640px with corrected visa labels
  (needs `pip install ultralytics`; roughly 1 h per epoch on 30% of the data).

## API contract for the front end
`POST /api/screen` (multipart/form-data): `document` (file, required), `selfie` (file, optional),
`liveness_pass` (`1` / `0`, optional), `annotate` (`true` default).

Response:
```json
{
  "decision": "pass | review | reject",
  "fraud_probability": 0.0041,
  "reasons": [{"code": "face_mismatch", "severity": "high", "message": "..."}],
  "modules": {
    "forged_characters": {"max_conf": 0.1, "boxes": 0, "boxes_in_mrz": 0, "threshold": 0.25},
    "photo_tamper": {"prob": 0.05, "threshold": 0.4437, "flagged": false},
    "mrz": {"legible": true, "checkdigit_fails": 0, "printed_mismatches": 1},
    "face_match": {"cosine": 0.79, "threshold": 0.3, "match": true, "doc_face_found": true, "selfie_face_found": true},
    "liveness": {"checked": true, "passed": true}
  },
  "evidence": {"mrz": {"doc_no": "...", "surname": "...", "checks": {}}, "forged_char_boxes": [], "doc_face_box": []},
  "annotated_document": "data:image/jpeg;base64,...",
  "timings_sec": {}, "total_sec": 2.1
}
```
Also: `GET /api/health`, `POST /api/document` (document only), `POST /api/face` (`image_a`, `image_b`).
