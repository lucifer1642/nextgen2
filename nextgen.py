"""
NextGen ID Screening: single-file CPU runtime and API.

Everything runs on CPU through ONNX Runtime. Nothing here needs a GPU, torch,
ultralytics or insightface.

  M1  forged-character detector   YOLO26s ONNX     models/fcd_yolo/weights/best.onnx  (fcd-v2, 640px tiles)
  M2  photo-tamper classifier     ViT-B/16 ONNX    models/vit_casia2/weights/best.onnx
  M3  OCR + MRZ rules             RapidOCR (PP-OCR ONNX) + ICAO 9303 check digits
  M4  face detection + matching   SCRFD + ArcFace  models/face/buffalo_l/*.onnx
  M5  fusion                      transparent weighted rules; uses a LightGBM
                                   model instead if models/fusion/fusion.txt exists

Commands
  python nextgen.py selftest                      load every model and run checks
  python nextgen.py calibrate-face                LFW dev pairs -> face thresholds (CPU, ~15 min)
  python nextgen.py screen DOC.jpg [SELFIE.jpg]   screen one document from the shell
  python nextgen.py serve [--port 8000]           start the API for the front end
  python nextgen.py train-portrait                M2 stage 2 photo-swap detector (CPU)
  python nextgen.py train-fusion                  M5 LightGBM fusion on screening composites (CPU)

API (all JSON; uploads are multipart/form-data)
  GET  /api/health
  POST /api/screen    document=<file> [selfie=<file>] [liveness_pass=1|0]
  POST /api/document  document=<file>                    (M1 + M2 + M3 only)
  POST /api/face      image_a=<file> image_b=<file>      (M4 only)

Code from the NextGen Colab notebook is reused where it runs on CPU (MRZ rules,
OCR, portrait crop, face thresholds, screen()). The training code for M1 and M2
ran on Kaggle GPUs and is kept in reference/notebook_code.py.
"""

import argparse
import base64
import hashlib
import json
import math
import re
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ============================================================================
# 0. Configuration
# ============================================================================
ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
PATHS = dict(
    yolo_onnx=MODELS / "fcd_yolo" / "weights" / "best.onnx",
    yolo_thresholds=MODELS / "fcd_yolo" / "config" / "thresholds.json",
    vit_onnx=MODELS / "vit_casia2" / "weights" / "best.onnx",
    vit_thresholds=MODELS / "vit_casia2" / "config" / "thresholds.json",
    scrfd_onnx=MODELS / "face" / "buffalo_l" / "det_10g.onnx",
    arcface_onnx=MODELS / "face" / "buffalo_l" / "w600k_r50.onnx",
    face_thresholds=MODELS / "face" / "thresholds.json",
    fusion_model=MODELS / "fusion" / "fusion.txt",
    fusion_thresholds=MODELS / "fusion" / "thresholds.json",
    portrait_dir=MODELS / "portrait_tamper",
    text_dir=MODELS / "text_tamper",
    deepfake_dir=MODELS / "deepfake",
    fusion_dir=MODELS / "fusion",
    lfw_dir=ROOT / "data" / "lfw",
)

# Defaults used until a calibration file exists.
DEFAULTS = dict(
    yolo_conf=0.50,          # models/fcd_yolo/config/thresholds.json (under 5% false alarms on clean generated documents)
    yolo_iou=0.45,
    yolo_imgsz=640,          # fcd-v2 was trained on 640x640 tiles (the ONNX input is fixed at this size)
    yolo_tile=True,          # scan larger documents with overlapping tiles at native resolution
    yolo_tile_overlap=128,
    yolo_max_side=1280,      # long side is reduced to this before tiling (at most 3 x 3 tiles)
    vit_threshold=0.4437,    # threshold at 10% val FPR on CASIA 2.0
    face_threshold=0.30,     # replaced by `calibrate-face` (FAR 0.1% on degraded LFW pairs)
    review=0.40,             # fusion: >= review -> "review"
    reject=0.70,             # fusion: >= reject -> "reject"
)

ORT_OPTS = ort.SessionOptions()
ORT_OPTS.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
PROVIDERS = ["CPUExecutionProvider"]

MEAN_HALF = np.array([0.5, 0.5, 0.5], np.float32)
STD_HALF = np.array([0.5, 0.5, 0.5], np.float32)


def load_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default if default is not None else {}


def session(path: Path) -> ort.InferenceSession:
    if not Path(path).exists():
        raise FileNotFoundError(f"model file missing: {path}")
    return ort.InferenceSession(str(path), sess_options=ORT_OPTS, providers=PROVIDERS)


# ============================================================================
# 1. Image helpers (from the notebook)
# ============================================================================
def decode_image(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode image (send JPG or PNG)")
    return img


def read_bgr(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def jpeg(img, quality):
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img


def to_chw(rgb, mean, std):
    x = (rgb.astype(np.float32) / 255.0 - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1))[None]


def crop_square(img, cx, cy, side, out):
    s = out / side
    M = np.array([[s, 0, out / 2 - s * cx], [0, s, out / 2 - s * cy]], dtype=np.float32)
    return cv2.warpAffine(img, M, (out, out), flags=cv2.INTER_CUBIC if s > 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def portrait_crop(img, bbox, out=224, margin=0.6):
    x1, y1, x2, y2 = bbox
    side = max(x2 - x1, y2 - y1) * (1 + margin)
    return jpeg(crop_square(img, (x1 + x2) / 2, (y1 + y2) / 2, side, out), 95)


def limit_size(img, max_side=2000):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def clean_num(v):
    """JSON-safe number: NaN/inf -> None, numpy -> python."""
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else round(float(v), 4)
    return v


# ============================================================================
# 2. M1: forged-character detector (YOLO26s ONNX, NMS done here)
# ============================================================================
class ForgedCharDetector:
    def __init__(self):
        self.sess = session(PATHS["yolo_onnx"])
        inp = self.sess.get_inputs()[0]
        self.input = inp.name
        thr = load_json(PATHS["yolo_thresholds"])
        self.conf = float(thr.get("conf_threshold", DEFAULTS["yolo_conf"]))
        self.iou = float(thr.get("iou_threshold", DEFAULTS["yolo_iou"]))
        # fcd-v2 is exported with a fixed 640x640 input; a dynamic export (fcd-v1) takes the size from the config
        fixed = inp.shape[2] if isinstance(inp.shape[2], int) else None
        self.size = int(fixed or thr.get("imgsz", DEFAULTS["yolo_imgsz"]))
        self.tile = bool(thr.get("tile", DEFAULTS["yolo_tile"]))
        self.overlap = min(int(thr.get("tile_overlap", DEFAULTS["yolo_tile_overlap"])), self.size // 2)
        self.max_side = max(int(thr.get("max_side", DEFAULTS["yolo_max_side"])), self.size)

    def letterbox(self, img):
        h, w = img.shape[:2]
        r = min(self.size / h, self.size / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (self.size - nw) / 2, (self.size - nh) / 2
        top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return canvas, r, left, top

    def _run(self, canvas, min_conf):
        """One size x size BGR canvas -> (N, 5) [x1, y1, x2, y2, conf] in canvas pixels, before NMS."""
        x = np.ascontiguousarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))[None]
        out = self.sess.run(None, {self.input: x.astype(np.float32) / 255.0})[0][0].T   # (N, 5)
        out = out[out[:, 4] >= min_conf]
        cx, cy, w, h, conf = out.T
        return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, conf], 1)

    def _starts(self, n):
        """Tile offsets along one axis: full coverage, at least `overlap` pixels shared by neighbours."""
        if n <= self.size:
            return [0]
        k = int(math.ceil((n - self.size) / (self.size - self.overlap))) + 1
        return sorted({int(round(v)) for v in np.linspace(0, n - self.size, k)})

    def predict(self, img_bgr, min_conf=0.05):
        """Returns all boxes >= min_conf as [x1, y1, x2, y2, conf] in original pixels."""
        H, W = img_bgr.shape[:2]
        if not self.tile or max(H, W) <= self.size:
            canvas, r, left, top = self.letterbox(img_bgr)
            b = self._run(canvas, min_conf)
            b[:, [0, 2]] = (b[:, [0, 2]] - left) / r
            b[:, [1, 3]] = (b[:, [1, 3]] - top) / r
        else:
            s = min(1.0, self.max_side / max(H, W))
            img = cv2.resize(img_bgr, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
            h, w = img.shape[:2]
            parts = []
            for y in self._starts(h):
                for x in self._starts(w):
                    tile = img[y:y + self.size, x:x + self.size]
                    th, tw = tile.shape[:2]
                    canvas = np.full((self.size, self.size, 3), 114, np.uint8)
                    canvas[:th, :tw] = tile
                    t = self._run(canvas, min_conf)
                    # a box cut by an inner tile edge is seen whole by the neighbouring tile, so drop it here
                    cut = ((t[:, 0] < 2) & (x > 0)) | ((t[:, 1] < 2) & (y > 0)) \
                        | ((t[:, 2] > tw - 2) & (x + tw < w)) | ((t[:, 3] > th - 2) & (y + th < h))
                    t = t[~cut]
                    t[:, [0, 2]] = (t[:, [0, 2]] + x) / s
                    t[:, [1, 3]] = (t[:, [1, 3]] + y) / s
                    parts.append(t)
            b = np.concatenate(parts)
        if not len(b):
            return np.zeros((0, 5), np.float32)
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
        xywh = np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
        keep = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), b[:, 4].tolist(), min_conf, self.iou)).reshape(-1)
        res = b[keep]
        return res[np.argsort(-res[:, 4])]


# ============================================================================
# 3. M4: face engine (SCRFD det_10g + ArcFace w600k_r50, from InsightFace buffalo_l)
# ============================================================================
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


class Face:
    __slots__ = ("bbox", "score", "kps", "embedding")

    def __init__(self, bbox, score, kps):
        self.bbox, self.score, self.kps, self.embedding = bbox, score, kps, None

    @property
    def area(self):
        return (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])


class FaceEngine:
    def __init__(self, det_thresh=0.5):
        self.det = session(PATHS["scrfd_onnx"])
        self.rec = session(PATHS["arcface_onnx"])
        self.det_in = self.det.get_inputs()[0].name
        self.rec_in = self.rec.get_inputs()[0].name
        self.det_thresh = det_thresh
        self.size = 640
        self.strides = (8, 16, 32)
        self._anchor_cache = {}

    def _anchors(self, h, w, stride):
        key = (h, w, stride)
        if key not in self._anchor_cache:
            centers = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
            centers = (centers * stride).reshape(-1, 2)
            self._anchor_cache[key] = np.stack([centers] * 2, axis=1).reshape(-1, 2)
        return self._anchor_cache[key]

    def detect(self, img_bgr, thresh=None):
        thresh = self.det_thresh if thresh is None else thresh
        h, w = img_bgr.shape[:2]
        scale = self.size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        canvas = np.zeros((self.size, self.size, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(img_bgr, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (self.size, self.size), (127.5, 127.5, 127.5), swapRB=True)
        outs = [o.reshape(-1, o.shape[-1]) for o in self.det.run(None, {self.det_in: blob})]
        # group outputs by kind (1 = score, 4 = box, 10 = keypoints), largest map first = stride 8
        by_kind = {k: sorted([o for o in outs if o.shape[1] == k], key=lambda o: -o.shape[0]) for k in (1, 4, 10)}
        boxes, scores, kpss = [], [], []
        for i, stride in enumerate(self.strides):
            sc = by_kind[1][i][:, 0]
            fh = fw = self.size // stride
            anchors = self._anchors(fh, fw, stride)
            pos = np.where(sc >= thresh)[0]
            if not len(pos):
                continue
            d = by_kind[4][i][pos] * stride
            a = anchors[pos]
            boxes.append(np.stack([a[:, 0] - d[:, 0], a[:, 1] - d[:, 1], a[:, 0] + d[:, 2], a[:, 1] + d[:, 3]], 1))
            k = by_kind[10][i][pos] * stride
            kpss.append(np.stack([a[:, 0:1] + k[:, 0::2], a[:, 1:2] + k[:, 1::2]], -1))
            scores.append(sc[pos])
        if not boxes:
            return []
        boxes = np.concatenate(boxes) / scale
        kpss = np.concatenate(kpss) / scale
        scores = np.concatenate(scores)
        xywh = np.stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], 1)
        keep = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), thresh, 0.4)).reshape(-1)
        return [Face(boxes[i], float(scores[i]), kpss[i]) for i in keep]

    def embed(self, img_bgr, face: Face):
        M = cv2.estimateAffinePartial2D(face.kps.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)[0]
        aligned = cv2.warpAffine(img_bgr, M, (112, 112), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(aligned, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        e = self.rec.run(None, {self.rec_in: blob})[0][0]
        face.embedding = e / (np.linalg.norm(e) + 1e-9)
        return face.embedding

    def largest(self, img_bgr, embed=True, thresh=None):
        faces = self.detect(img_bgr, thresh)
        if not faces:
            return None
        f = max(faces, key=lambda f: f.area)
        if embed:
            self.embed(img_bgr, f)
        return f


# ============================================================================
# 4. M2: photo-tamper classifier (ViT-B/16 ONNX, CASIA 2.0 stage 1)
# ============================================================================
class PhotoTamper:
    def __init__(self):
        self.sess = session(PATHS["vit_onnx"])
        self.input = self.sess.get_inputs()[0].name
        thr = load_json(PATHS["vit_thresholds"])
        self.threshold = float(thr.get("threshold_at_10pct_val_fpr", DEFAULTS["vit_threshold"]))

    def prob(self, crop_bgr):
        """P(tampered) for a 224x224 crop, preprocessed like the CASIA validation set."""
        img = cv2.resize(crop_bgr, (224, 224), interpolation=cv2.INTER_AREA)
        x = to_chw(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), MEAN_HALF, STD_HALF)
        return float(softmax(self.sess.run(None, {self.input: x})[0])[0, 1])


MEAN_IMNET = np.array([0.485, 0.456, 0.406], np.float32)
STD_IMNET = np.array([0.229, 0.224, 0.225], np.float32)


class PortraitTamper:
    """M2 stage 2: photo-swap detector on the document portrait (trained by `train-portrait`)."""

    def __init__(self):
        d = PATHS["portrait_dir"]
        self.sess = session(d / "weights" / "best.onnx")
        self.input = self.sess.get_inputs()[0].name
        thr = load_json(d / "config" / "thresholds.json")
        self.threshold = float(thr.get("thr_fpr_10pct", 0.5))
        self.size = int(thr.get("img_size", 224))

    @staticmethod
    def available():
        return (PATHS["portrait_dir"] / "weights" / "best.onnx").exists()

    def prob(self, crop_bgr):
        img = cv2.resize(crop_bgr, (224, 224), interpolation=cv2.INTER_AREA)
        if self.size != 224:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = to_chw(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), MEAN_IMNET, STD_IMNET)
        return float(softmax(self.sess.run(None, {self.input: x})[0])[0, 1])


class TextTamper:
    """M3 text-field tamper classifier on OCR field crops (trained by `train-text`)."""

    def __init__(self):
        d = PATHS["text_dir"]
        self.sess = session(d / "weights" / "best.onnx")
        self.input = self.sess.get_inputs()[0].name
        self.threshold = float(load_json(d / "config" / "thresholds.json").get("thr_fpr_10pct", 0.5))

    @staticmethod
    def available():
        return (PATHS["text_dir"] / "weights" / "best.onnx").exists()

    def probs(self, doc, ocr, limit=48):
        H, W = doc.shape[:2]
        fields = [o for o in ocr if o["score"] >= 0.5 and o["box"][2] - o["box"][0] >= 16 and o["box"][3] - o["box"][1] >= 8][:limit]
        if not fields:
            return [], np.array([])
        xs = []
        for o in fields:
            x1, y1, x2, y2 = o["box"]
            crop = doc[max(int(y1) - 4, 0):min(int(y2) + 4, H), max(int(x1) - 4, 0):min(int(x2) + 4, W)]
            img = letterbox_field(crop)
            xs.append(to_chw(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), MEAN_IMNET, STD_IMNET)[0])
        logits = self.sess.run(None, {self.input: np.stack(xs)})[0]
        return fields, softmax(logits)[:, 1]


class DeepfakeDetector:
    """Pretrained ViT deepfake detector (Hugging Face, Apache-2.0) run on the selfie face crop."""

    def __init__(self):
        d = PATHS["deepfake_dir"]
        self.sess = session(d / "deepfake_vit.onnx")
        card = load_json(d / "model_card.json")
        self.fake_index = int(card.get("fake_index", 1))
        self.mean = np.array(card.get("image_mean") or [0.5] * 3, np.float32)
        self.std = np.array(card.get("image_std") or [0.5] * 3, np.float32)
        self.threshold = float(card.get("threshold", 0.5))   # calibrated on real LFW faces (1% false alarms)

    @staticmethod
    def available():
        return (PATHS["deepfake_dir"] / "deepfake_vit.onnx").exists()

    def prob(self, img, face):
        crop = portrait_crop(img, face.bbox, out=224)
        x = to_chw(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), self.mean, self.std)
        return float(softmax(self.sess.run(None, {"input": x})[0])[0, self.fake_index])


# ============================================================================
# 5. M3: OCR + MRZ rules (ICAO 9303), from the notebook
# ============================================================================
from rapidfuzz import fuzz  # noqa: E402

WEIGHTS = (7, 3, 1)
DIGIT_FIX = str.maketrans("OQDIZSBG", "00012586")
MONTHS = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
DATE_RE = re.compile(r"(\d{1,2})[\s/.\-]*([A-Za-z]{3,9}|\d{1,2})[\s/.\-]*(\d{4}|\d{2})\b")


def char_value(c):
    if c.isdigit():
        return int(c)
    if "A" <= c <= "Z":
        return ord(c) - 55
    return 0


def check_digit(s):
    return sum(char_value(c) * WEIGHTS[i % 3] for i, c in enumerate(s)) % 10


def fix_digits(s):
    return s.translate(DIGIT_FIX)


def field_ok(field, check, numeric):
    f = fix_digits(field) if numeric else field
    c = fix_digits(check)
    return c.isdigit() and check_digit(f) == int(c)


def clean_line(t):
    t = t.upper().replace(" ", "")
    for ch in "«‹〈＜":
        t = t.replace(ch, "<")
    return re.sub(r"[^A-Z0-9<]", "", t)


def parse_mrz(ocr):
    lines = []
    for o in ocr:
        t = clean_line(o["text"])
        if len(t) >= 28 and "<" in t:
            lines.append((o["box"], t))
    lines.sort(key=lambda x: x[0][1])
    if len(lines) < 2:
        return None
    (b1, l1), (b2, l2) = lines[-2], lines[-1]
    L = min((44, 36), key=lambda n: abs((len(l1) + len(l2)) / 2 - n))
    if abs(len(l1) - L) > 3 or abs(len(l2) - L) > 3:
        return None
    l1, l2 = (l1 + "<" * L)[:L], (l2 + "<" * L)[:L]
    kind = "visa" if l1.startswith("V") else "passport"
    doc_no, nat, sex = l2[0:9], l2[10:13], l2[20]
    dob, exp = fix_digits(l2[13:19]), fix_digits(l2[21:27])
    checks = {
        "document_number": field_ok(doc_no, l2[9], False),
        "date_of_birth": field_ok(dob, l2[19], True),
        "expiry_date": field_ok(exp, l2[27], True),
    }
    if L == 44 and kind == "passport":
        pn, pn_chk = l2[28:42], l2[42]
        checks["personal_number"] = pn_chk in "<0" if set(pn) == {"<"} else field_ok(pn, pn_chk, False)
        comp = l2[0:9] + fix_digits(l2[9]) + dob + fix_digits(l2[19]) + exp + fix_digits(l2[27]) + pn + fix_digits(l2[42])
        last = fix_digits(l2[43])
        checks["composite"] = last.isdigit() and check_digit(comp) == int(last)
    sur, _, giv = l1[5:L].partition("<<")
    region = (min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3]))
    return dict(kind=kind, length=L, line1=l1, line2=l2, doc_no=doc_no.replace("<", ""), nat=nat.replace("<", ""),
                dob=dob, exp=exp, sex=sex, surname=sur.replace("<", " ").strip(), given=giv.replace("<", " ").strip(),
                checks=checks, fails=sum(not v for v in checks.values()), region=region)


def printed_dates(texts):
    found = set()
    for t in texts:
        for d, m, y in DATE_RE.findall(t):
            mm = int(m) if m.isdigit() else MONTHS.get(m[:3].upper())
            if mm and 1 <= mm <= 12:
                found.add(f"{int(y) % 100:02d}{mm:02d}{int(d):02d}")
    return found


def printed_texts(ocr, region):
    return [o["text"] for o in ocr if not (region[1] - 6 <= (o["box"][1] + o["box"][3]) / 2 <= region[3] + 6)]


def printed_mismatches(m, texts):
    """Compare MRZ fields with the printed (visual zone) text. Returns (count, list of mismatched fields)."""
    blob = " ".join(texts).upper()
    squeezed = blob.replace(" ", "")
    dates = printed_dates(texts)
    bad = []
    if m["dob"] not in dates:
        bad.append("date_of_birth")
    if m["exp"] not in dates:
        bad.append("expiry_date")
    if len(m["doc_no"]) >= 5 and fuzz.partial_ratio(m["doc_no"], squeezed) < 85:
        bad.append("document_number")
    if m["surname"] and fuzz.partial_ratio(m["surname"].upper(), blob) < 80:
        bad.append("surname")
    if m["sex"] in ("M", "F") and re.search(rf"\b{m['sex']}\b", blob) is None:
        bad.append("sex")
    if m["nat"] and m["nat"] not in squeezed:
        bad.append("nationality")
    return len(bad), bad


def m3_rules(ocr):
    m = parse_mrz(ocr)
    if m is None:
        return dict(mrz_legible=0, mrz_checkdigit_fail_count=float("nan"), mrz_printed_mismatch_count=float("nan")), None
    n, bad = printed_mismatches(m, printed_texts(ocr, m["region"]))
    m["printed_mismatches"] = bad
    return dict(mrz_legible=1, mrz_checkdigit_fail_count=m["fails"], mrz_printed_mismatch_count=n), m


def selftest_mrz():
    l1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
    l2 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
    printed = dict(text="ERIKSSON ANNA MARIA L898902C3 12 AUG 1974 15 APR 2012 F UTO", score=1.0, box=(0, 100, 900, 140))
    good = [dict(text=l1, score=1.0, box=(0, 900, 1000, 940)), dict(text=l2, score=1.0, box=(0, 950, 1000, 990)), printed]
    rules, _ = m3_rules(good)
    assert rules["mrz_legible"] == 1 and rules["mrz_checkdigit_fail_count"] == 0, rules
    assert rules["mrz_printed_mismatch_count"] == 0, rules
    bad = [good[0], dict(good[1], text=l2.replace("7408122", "7408123")), printed]
    rules_bad, _ = m3_rules(bad)
    assert rules_bad["mrz_checkdigit_fail_count"] >= 2, rules_bad
    return rules, rules_bad


class OCREngine:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.ocr = RapidOCR()

    def __call__(self, img, max_side=1600):
        h, w = img.shape[:2]
        s = min(1.0, max_side / max(h, w))
        small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1.0 else img
        res, _ = self.ocr(small)
        out = []
        for box, text, score in res or []:
            pts = np.array(box, dtype=np.float32) / s
            x1, y1 = pts.min(0)
            x2, y2 = pts.max(0)
            out.append(dict(text=str(text), score=float(score), box=(float(x1), float(y1), float(x2), float(y2))))
        return out


# ============================================================================
# 6. M5: fusion and decision
# ============================================================================
FEATURES = [
    "yolo_max_conf", "yolo_num_boxes", "yolo_boxes_in_mrz",
    "photo_tamper_prob", "photo_splice_prob",
    "mrz_legible", "mrz_checkdigit_fail_count", "mrz_printed_mismatch_count",
    "text_tamper_max_prob", "text_tamper_mean_prob",
    "face_cosine", "doc_face_found", "selfie_face_found",
    "deepfake_prob",
]


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def rule_fusion(f, face_thr, vit_thr, yolo_conf):
    """Noisy-OR of per-module risks. Weights reflect how reliable each module is:
    face mismatch and MRZ check-digit failures are strong, M1 is weak (fcd-v2 test mAP50 0.14)."""
    risks = {}
    if f.get("face_cosine") is not None and not math.isnan(f["face_cosine"]):
        risks["face_mismatch"] = (0.90, sigmoid((face_thr - f["face_cosine"]) / 0.04))
    if f.get("mrz_legible") == 1:
        risks["mrz_check_digits"] = (0.85, min(f["mrz_checkdigit_fail_count"], 2) / 2)
        risks["mrz_vs_printed"] = (0.45, min(max(f["mrz_printed_mismatch_count"] - 1, 0), 3) / 3)
    if f.get("photo_tamper_prob") is not None and not math.isnan(f["photo_tamper_prob"]):
        risks["photo_tamper"] = (0.55, sigmoid((f["photo_tamper_prob"] - vit_thr) / 0.08))
    if f.get("yolo_max_conf", 0) > 0:
        risks["forged_characters"] = (0.35, sigmoid((f["yolo_max_conf"] - yolo_conf) / 0.05) * min(f["yolo_num_boxes"], 3) / 3
                                      if f["yolo_num_boxes"] else 0.0)
    keep = 1.0
    for w, r in risks.values():
        keep *= 1 - w * r
    return 1 - keep, {k: round(w * r, 4) for k, (w, r) in risks.items()}


class Fusion:
    def __init__(self):
        self.lgb, self.cal = None, None
        thr = load_json(PATHS["fusion_thresholds"])
        self.review = float(thr.get("review", DEFAULTS["review"]))
        self.reject = float(thr.get("reject", DEFAULTS["reject"]))
        self.features = thr.get("features", FEATURES)
        if PATHS["fusion_model"].exists():
            import lightgbm as lgb
            self.lgb = lgb.Booster(model_file=str(PATHS["fusion_model"]))
            cal = PATHS["fusion_model"].with_name("calibrator.pkl")
            if cal.exists():
                import joblib
                self.cal = joblib.load(cal)
        self.kind = "lightgbm" if self.lgb is not None else "rules"

    def score(self, feats, face_thr, vit_thr, yolo_conf):
        if self.lgb is not None:
            import pandas as pd
            x = pd.DataFrame([{k: feats.get(k, np.nan) for k in self.features}]).astype(float)
            p = float(self.lgb.predict(x)[0])
            if self.cal is not None:      # notebook: isotonic if >= 1000 rows, else Platt on the logit
                q = float(np.clip(p, 1e-6, 1 - 1e-6))
                if hasattr(self.cal, "predict_proba"):
                    p = float(self.cal.predict_proba([[math.log(q / (1 - q))]])[0, 1])
                else:
                    p = float(self.cal.predict([q])[0])
            return p, {}
        return rule_fusion(feats, face_thr, vit_thr, yolo_conf)

    def decide(self, p, liveness_pass):
        if liveness_pass is not None and liveness_pass < 1:
            return "reject"
        if p >= self.reject:
            return "reject"
        if p >= self.review:
            return "review"
        return "pass"


# ============================================================================
# 7. Screening pipeline
# ============================================================================
class Screener:
    def __init__(self, load_ocr=True):
        t = time.time()
        self.m1 = ForgedCharDetector()
        self.m2 = PhotoTamper()                                          # stage 1: CASIA splice detector
        self.m2p = PortraitTamper() if PortraitTamper.available() else None   # stage 2: portrait photo-swap
        self.photo_thr = self.m2p.threshold if self.m2p else self.m2.threshold
        self.m3t = TextTamper() if TextTamper.available() else None
        self.deepfake = DeepfakeDetector() if DeepfakeDetector.available() else None
        self.face = FaceEngine()
        self.ocr = OCREngine() if load_ocr else None
        self.fusion = Fusion()
        fthr = load_json(PATHS["face_thresholds"])
        self.face_threshold = float(fthr.get("face_match_threshold", DEFAULTS["face_threshold"]))
        self.face_calibrated = "face_match_threshold" in fthr
        self.lock = threading.Lock()
        self.load_seconds = round(time.time() - t, 1)

    def info(self):
        return dict(
            models=dict(m1="YOLO26s forged-character detector (ONNX)", m2="ViT-B/16 photo tamper, CASIA 2.0 (ONNX)",
                        m2_portrait="portrait photo-swap detector (ONNX)" if self.m2p else "not trained",
                        m3_text="text-field tamper classifier (ONNX)" if self.m3t else "not trained",
                        deepfake="pretrained ViT deepfake detector (ONNX)" if self.deepfake else "not installed",
                        m3="RapidOCR + ICAO 9303 MRZ rules", m4="SCRFD + ArcFace buffalo_l (ONNX)", m5=f"fusion: {self.fusion.kind}"),
            thresholds=dict(yolo_conf=self.m1.conf, vit_splice=self.m2.threshold, photo_tamper=self.photo_thr, face_match=self.face_threshold,
                            face_calibrated=self.face_calibrated, review=self.fusion.review, reject=self.fusion.reject),
            load_seconds=self.load_seconds, device="cpu",
        )

    # ---- module runners ---------------------------------------------------
    def analyse_document(self, doc):
        timings, feats, ev = {}, {}, {}
        t = time.time()
        ocr = self.ocr(doc) if self.ocr else []
        rules, mrz = m3_rules(ocr)
        feats.update(rules)
        timings["ocr_mrz"] = time.time() - t

        H, W = doc.shape[:2]
        region = mrz["region"] if mrz else (0, 0.78 * H, W, H)
        t = time.time()
        dets = self.m1.predict(doc)
        timings["m1_yolo"] = time.time() - t
        strong = dets[dets[:, 4] >= self.m1.conf]
        mid_y = (strong[:, 1] + strong[:, 3]) / 2
        feats["yolo_max_conf"] = float(dets[:, 4].max()) if len(dets) else 0.0
        feats["yolo_num_boxes"] = int(len(strong))
        feats["yolo_boxes_in_mrz"] = int(((mid_y >= region[1] - 5) & (mid_y <= region[3] + 5)).sum())
        feats["text_tamper_max_prob"] = float("nan")
        feats["text_tamper_mean_prob"] = float("nan")
        ev["text_tamper_fields"] = []
        if self.m3t is not None:
            t = time.time()
            fields, probs = self.m3t.probs(doc, ocr)
            if len(probs):
                feats["text_tamper_max_prob"] = float(probs.max())
                feats["text_tamper_mean_prob"] = float(probs.mean())
                ev["text_tamper_fields"] = [dict(text=o["text"], box=[round(v, 1) for v in o["box"]], prob=round(float(p), 4))
                                            for o, p in zip(fields, probs) if p >= self.m3t.threshold]
            timings["m3_text_tamper"] = time.time() - t

        t = time.time()
        face = self.face.largest(doc)
        timings["m4_doc_face"] = time.time() - t
        feats["doc_face_found"] = int(face is not None)
        t = time.time()
        crop = portrait_crop(doc, face.bbox) if face is not None else None
        feats["photo_splice_prob"] = self.m2.prob(crop) if crop is not None else float("nan")
        timings["m2_vit"] = time.time() - t
        t = time.time()
        if self.m2p is not None:
            feats["photo_tamper_prob"] = self.m2p.prob(crop) if crop is not None else float("nan")
            timings["m2_portrait"] = time.time() - t
        else:
            feats["photo_tamper_prob"] = feats["photo_splice_prob"]

        ev["forged_char_boxes"] = [[round(float(v), 1) for v in b[:4]] + [round(float(b[4]), 3)] for b in strong]
        ev["doc_face_box"] = [round(float(v), 1) for v in face.bbox] if face is not None else None
        ev["mrz"] = None if mrz is None else {k: mrz[k] for k in ("kind", "length", "line1", "line2", "doc_no", "nat", "dob", "exp", "sex",
                                                                    "surname", "given", "checks", "fails", "printed_mismatches")}
        ev["mrz_region"] = [round(float(v), 1) for v in mrz["region"]] if mrz else None
        ev["ocr_text"] = [o["text"] for o in ocr if o["score"] >= 0.5][:80]
        ev["ocr_items"] = [dict(text=o["text"], score=round(o["score"], 4)) for o in ocr if o["score"] >= 0.5][:80]
        return feats, ev, face, timings

    def match_faces(self, img_a, img_b, face_a=None):
        fa = face_a if face_a is not None else self.face.largest(img_a)
        fb = self.face.largest(img_b)
        if fa is None or fb is None:
            return float("nan"), fa, fb
        return float(fa.embedding @ fb.embedding), fa, fb

    # ---- full screen --------------------------------------------------------
    def screen(self, doc, selfie=None, liveness_pass=None, annotate=True):
        t0 = time.time()
        doc = limit_size(doc)
        with self.lock:
            feats, ev, doc_face, timings = self.analyse_document(doc)
            feats["selfie_face_found"] = float("nan")
            feats["face_cosine"] = float("nan")
            feats["deepfake_prob"] = float("nan")       # no deepfake model in this build
            if selfie is not None:
                selfie = limit_size(selfie, 1280)
                t = time.time()
                cos, _, sface = self.match_faces(doc, selfie, face_a=doc_face)
                timings["m4_face_match"] = time.time() - t
                feats["selfie_face_found"] = int(sface is not None)
                feats["face_cosine"] = cos
                if self.deepfake is not None and sface is not None:
                    t = time.time()
                    feats["deepfake_prob"] = self.deepfake.prob(selfie, sface)
                    timings["deepfake"] = time.time() - t
                ev["selfie_face_box"] = [round(float(v), 1) for v in sface.bbox] if sface is not None else None
            p, contrib = self.fusion.score(feats, self.face_threshold, self.photo_thr, self.m1.conf)

        decision = self.fusion.decide(p, liveness_pass)
        reasons = self.reasons(feats, ev, liveness_pass, selfie is not None)
        if decision == "pass" and any(r["severity"] == "high" for r in reasons):
            decision = "review"
        out = dict(
            decision=decision,
            fraud_probability=round(float(p), 4),
            fusion=self.fusion.kind,
            reasons=reasons,
            contributions=contrib,
            modules=dict(
                forged_characters=dict(max_conf=clean_num(feats["yolo_max_conf"]), boxes=feats["yolo_num_boxes"],
                                       boxes_in_mrz=feats["yolo_boxes_in_mrz"], threshold=self.m1.conf),
                photo_tamper=dict(prob=clean_num(feats["photo_tamper_prob"]), threshold=round(self.photo_thr, 4),
                                  flagged=bool(feats["photo_tamper_prob"] >= self.photo_thr) if feats["doc_face_found"] else None,
                                  splice_prob=clean_num(feats["photo_splice_prob"])),
                mrz=dict(legible=bool(feats["mrz_legible"]), checkdigit_fails=clean_num(feats["mrz_checkdigit_fail_count"]),
                         printed_mismatches=clean_num(feats["mrz_printed_mismatch_count"])),
                face_match=dict(cosine=clean_num(feats["face_cosine"]), threshold=round(self.face_threshold, 4),
                                match=(bool(feats["face_cosine"] >= self.face_threshold) if not math.isnan(feats["face_cosine"]) else None),
                                doc_face_found=bool(feats["doc_face_found"]),
                                selfie_face_found=None if selfie is None else bool(feats["selfie_face_found"])),
                text_tamper=dict(max_prob=clean_num(feats["text_tamper_max_prob"]), mean_prob=clean_num(feats["text_tamper_mean_prob"]),
                                 threshold=round(self.m3t.threshold, 4) if self.m3t else None,
                                 flagged_fields=len(ev.get("text_tamper_fields", []))),
                deepfake=dict(prob=clean_num(feats["deepfake_prob"]), threshold=self.deepfake.threshold if self.deepfake else None,
                              flagged=(bool(feats["deepfake_prob"] >= self.deepfake.threshold)
                                       if self.deepfake and not math.isnan(feats["deepfake_prob"]) else None)),
                liveness=dict(checked=liveness_pass is not None, passed=None if liveness_pass is None else bool(liveness_pass >= 1)),
            ),
            features={k: clean_num(v) for k, v in feats.items()},
            evidence=ev,
            timings_sec={k: round(v, 3) for k, v in timings.items()},
            total_sec=round(time.time() - t0, 3),
        )
        if annotate:
            out["annotated_document"] = self.annotate(doc, ev)
        return out

    def reasons(self, f, ev, liveness_pass, has_selfie):
        R = []

        def add(code, severity, msg):
            R.append(dict(code=code, severity=severity, message=msg))

        if liveness_pass is not None and liveness_pass < 1:
            add("liveness_failed", "high", "Liveness challenge was not passed.")
        if has_selfie:
            if not f["doc_face_found"]:
                add("no_doc_face", "medium", "No face found on the document, so face matching was skipped.")
            elif f["selfie_face_found"] == 0:
                add("no_selfie_face", "medium", "No face found in the selfie.")
            elif f["face_cosine"] < self.face_threshold:
                add("face_mismatch", "high", f"Selfie does not match the document photo (similarity {f['face_cosine']:.2f} < {self.face_threshold:.2f}).")
        if f["mrz_legible"] == 1:
            if f["mrz_checkdigit_fail_count"] > 0:
                failed = [k for k, v in ev["mrz"]["checks"].items() if not v]
                add("mrz_checkdigit", "high", "MRZ check digit failed: " + ", ".join(failed) + ".")
            if f["mrz_printed_mismatch_count"] >= 2:
                add("mrz_mismatch", "medium", "Printed fields differ from the MRZ: " + ", ".join(ev["mrz"]["printed_mismatches"]) + ".")
        else:
            add("mrz_unreadable", "info", "No machine-readable zone was read, so MRZ rules were skipped.")
        if f["doc_face_found"] and f["photo_tamper_prob"] >= self.photo_thr:
            add("photo_tamper", "medium", f"Document photo looks edited (score {f['photo_tamper_prob']:.2f}).")
        if ev.get("text_tamper_fields"):
            add("text_tamper", "medium", f"{len(ev['text_tamper_fields'])} printed field(s) look re-printed: "
                + ", ".join(x["text"] for x in ev["text_tamper_fields"][:3]) + ".")
        if self.deepfake is not None and not math.isnan(f.get("deepfake_prob", float("nan"))) and f["deepfake_prob"] >= self.deepfake.threshold:
            add("deepfake", "high", f"Selfie looks synthetic (deepfake score {f['deepfake_prob']:.2f}).")
        if f["yolo_num_boxes"] > 0:
            add("forged_characters", "low", f"{f['yolo_num_boxes']} character region(s) flagged as possibly altered.")
        return R

    @staticmethod
    def annotate(doc, ev, max_side=1200):
        vis = doc.copy()
        thick = max(2, int(max(vis.shape[:2]) / 500))
        for x1, y1, x2, y2, c in ev["forged_char_boxes"]:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), thick)
        for f in ev.get("text_tamper_fields", []):
            x1, y1, x2, y2 = f["box"]
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 140, 255), thick)
        if ev.get("doc_face_box"):
            x1, y1, x2, y2 = ev["doc_face_box"]
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), thick)
        if ev.get("mrz_region"):
            x1, y1, x2, y2 = ev["mrz_region"]
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (255, 128, 0), thick)
        vis = limit_size(vis, max_side)
        ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode()


# ============================================================================
# 8. Face threshold calibration on LFW (CPU, no training)
# ============================================================================
def degrade(img, rng):
    """Simulate a printed passport portrait: downscale, blur, JPEG 30-60, noise."""
    h, w = img.shape[:2]
    if rng.random() < 0.5:
        s = rng.uniform(0.5, 0.8)
        img = cv2.resize(cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    k = int(rng.choice([1, 3, 3, 5]))
    if k > 1:
        img = cv2.GaussianBlur(img, (k, k), 0)
    img = jpeg(img, rng.integers(30, 61))
    noise = rng.normal(0, rng.uniform(2, 7), img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def calibrate_face(lfw_dir: Path, n_impostors=100_000, seed=42, max_dev_pairs=None, max_test_pairs=None):
    from sklearn.metrics import roc_auc_score
    lfw_dir = Path(lfw_dir)
    img_root = lfw_dir / "lfw"

    def load_pairs(name):
        lines = (lfw_dir / name).read_text().split("\n")[1:]
        out = []
        for ln in lines:
            p = ln.split()
            if len(p) == 3:
                out.append((img_root / p[0] / f"{p[0]}_{int(p[1]):04d}.jpg", img_root / p[0] / f"{p[0]}_{int(p[2]):04d}.jpg", 1))
            elif len(p) == 4:
                out.append((img_root / p[0] / f"{p[0]}_{int(p[1]):04d}.jpg", img_root / p[2] / f"{p[2]}_{int(p[3]):04d}.jpg", 0))
        return [t for t in out if t[0].exists() and t[1].exists()]

    dev, test = load_pairs("pairsDevTrain.txt"), load_pairs("pairsDevTest.txt")
    r0 = np.random.default_rng(seed)
    if max_dev_pairs and len(dev) > max_dev_pairs:
        dev = [dev[i] for i in sorted(r0.choice(len(dev), max_dev_pairs, replace=False))]
    if max_test_pairs and len(test) > max_test_pairs:
        test = [test[i] for i in sorted(r0.choice(len(test), max_test_pairs, replace=False))]
    print(f"dev pairs {len(dev)} | test pairs {len(test)}")
    eng = FaceEngine(det_thresh=0.3)

    def emb(img):
        f = eng.largest(img)
        return None if f is None else f.embedding

    rng = np.random.default_rng(seed)
    files = sorted({p for a, b, _ in dev for p in (a, b)})
    clean, deg, ident = [], [], []
    t = time.time()
    for i, p in enumerate(files):
        img = read_bgr(p)
        c, d = emb(img), emb(degrade(img, rng))
        if c is not None and d is not None:
            clean.append(c), deg.append(d), ident.append(p.parent.name)
        if i % 250 == 0:
            print(f"  dev embeddings {i}/{len(files)}  {time.time() - t:.0f}s", flush=True)
    clean, deg, ident = np.stack(clean), np.stack(deg), np.array(ident)
    i = rng.integers(0, len(ident), n_impostors)
    j = rng.integers(0, len(ident), n_impostors)
    keep = ident[i] != ident[j]
    imp = {"clean": (clean[i[keep]] * clean[j[keep]]).sum(1), "degraded": (clean[i[keep]] * deg[j[keep]]).sum(1)}
    THR = {k: {"far_0.1pct": float(np.quantile(v, 0.999)), "far_1pct": float(np.quantile(v, 0.99))} for k, v in imp.items()}
    print("impostor pairs:", int(keep.sum()), "| thresholds:", THR)

    rng = np.random.default_rng(seed + 1)
    rows = []
    for k, (a, b, y) in enumerate(test):
        ia, ib = read_bgr(a), read_bgr(b)
        ea, eb, ed = emb(ia), emb(ib), emb(degrade(ib, rng))
        if ea is not None and eb is not None and ed is not None:
            rows.append((float(ea @ eb), float(ea @ ed), y))
        if k % 200 == 0:
            print(f"  test pairs {k}/{len(test)}", flush=True)
    S = np.array(rows)
    report = {}
    from sklearn.metrics import roc_curve
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for col, kind in ((0, "clean"), (1, "degraded")):
        fpr, tpr, _ = roc_curve(S[:, 2], S[:, col])
        ax[0].plot(np.maximum(fpr, 1e-4), tpr, label=f"{kind} (AUC {roc_auc_score(S[:, 2], S[:, col]):.4f})")
    ax[0].axvline(1e-3, ls="--", c="gray", lw=1, label="FAR 0.1%")
    ax[0].set(xscale="log", title="Face verification ROC (LFW DevTest)", xlabel="false accept rate", ylabel="true accept rate")
    ax[0].legend()
    bins = np.linspace(-0.3, 1, 53)
    ax[1].hist(S[S[:, 2] == 1, 1], bins=bins, alpha=0.6, label="same person (degraded)")
    ax[1].hist(S[S[:, 2] == 0, 1], bins=bins, alpha=0.6, label="different people (degraded)")
    ax[1].axvline(THR["degraded"]["far_0.1pct"], ls="--", c="k", lw=1, label="threshold")
    ax[1].set(title="Cosine similarity distribution", xlabel="cosine similarity")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    PATHS["face_thresholds"].parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PATHS["face_thresholds"].parent / "roc.png")
    plt.close(fig)
    for col, kind in ((0, "clean"), (1, "degraded")):
        s, y = S[:, col], S[:, 2]
        thr = THR[kind]["far_0.1pct"]
        report[kind] = dict(auc=float(roc_auc_score(y, s)), threshold_far_0_1pct=thr,
                            tar_at_far_0_1pct=float((s[y == 1] >= thr).mean()), observed_far=float((s[y == 0] >= thr).mean()),
                            accuracy_at_threshold=float(((s >= thr) == y).mean()))
    report["n_test_pairs_scored"] = len(rows)
    out_dir = PATHS["face_thresholds"].parent
    out_dir.mkdir(parents=True, exist_ok=True)
    face_thr = THR["degraded"]["far_0.1pct"]
    json.dump(dict(thresholds=THR, face_match_threshold=face_thr,
                   note="FAR 0.1% on impostor pairs of LFW DevTrain identities, one side degraded to mimic a passport portrait"),
              open(PATHS["face_thresholds"], "w"), indent=2)
    json.dump(report, open(out_dir / "metrics.json", "w"), indent=2)
    json.dump(dict(model="InsightFace buffalo_l: SCRFD det_10g + ArcFace w600k_r50 (pretrained, no training)",
                   calibration=f"LFW pairsDevTrain ({len(dev)} pairs sampled) + {int(keep.sum())} random impostor pairs; evaluated on {len(rows)} pairsDevTest pairs",
                   degradation="downscale, blur, JPEG 30-60, gaussian noise on one image of each pair",
                   licence_note="buffalo_l weights are for non-commercial research use"),
              open(out_dir / "model_card.json", "w"), indent=2)
    print(json.dumps(report, indent=2))
    return report


# ============================================================================
# 9. API (FastAPI) for the front end
# ============================================================================
def create_app():
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware

    app = FastAPI(title="NextGen ID Screening", version="1.0")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    state = {}

    def screener():
        if "s" not in state:
            state["s"] = Screener()
        return state["s"]

    @app.on_event("startup")
    def _load():
        screener()

    def read_upload(f: UploadFile | None, name):
        if f is None:
            return None
        data = f.file.read()
        if not data:
            return None
        try:
            return decode_image(data)
        except ValueError as e:
            raise HTTPException(400, f"{name}: {e}")

    def parse_liveness(v):
        if v is None or str(v).strip() == "":
            return None
        try:
            return float(v)
        except ValueError:
            return 1.0 if str(v).lower() in ("true", "yes", "pass") else 0.0

    @app.get("/api/health")
    def health():
        return dict(status="ok", **screener().info())

    @app.post("/api/screen")
    def screen(document: UploadFile = File(...), selfie: UploadFile | None = File(None),
               liveness_pass: str | None = Form(None), annotate: bool = Form(True)):
        doc = read_upload(document, "document")
        if doc is None:
            raise HTTPException(400, "document is empty")
        return screener().screen(doc, read_upload(selfie, "selfie"), parse_liveness(liveness_pass), annotate)

    @app.post("/api/document")
    def document(document: UploadFile = File(...)):
        doc = read_upload(document, "document")
        if doc is None:
            raise HTTPException(400, "document is empty")
        return screener().screen(doc, None, None, True)

    @app.post("/api/face")
    def face(image_a: UploadFile = File(...), image_b: UploadFile = File(...)):
        a, b = read_upload(image_a, "image_a"), read_upload(image_b, "image_b")
        s = screener()
        with s.lock:
            cos, fa, fb = s.match_faces(a, b)
        return dict(cosine=clean_num(cos), threshold=round(s.face_threshold, 4),
                    match=None if math.isnan(cos) else bool(cos >= s.face_threshold),
                    face_a_found=fa is not None, face_b_found=fb is not None)

    add_frontend_routes(app, screener)
    return app


# ============================================================================
# 9b. CPU training: M2 stage 2 (portrait photo-swap) and M5 fusion
#     Same structure as the notebook: config -> manifest (group split) -> dataset
#     -> model -> train loop (best/last, history) -> reload check -> ONNX parity
#     -> test once -> metrics.json, model_card.json, plots.
# ============================================================================
SEED = 42
DATA_DIR = ROOT / "data"


def seed_all(s=SEED):
    import random
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def identity_split(name):
    """Group split by identity (70/15/15): no person appears in two splits."""
    h = int(hashlib.md5(name.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"


def lfw_identities(lfw_dir):
    root = Path(lfw_dir) / "lfw"
    return {d.name: sorted(d.glob("*.jpg")) for d in sorted(root.iterdir()) if d.is_dir()}


def paste_face(dst, donor, cx, cy, w, h, rng):
    """cv2.seamlessClone paste of a donor face (notebook M2 stage 2)."""
    dh, dw = dst.shape[:2]
    w = int(np.clip(w * rng.uniform(0.9, 1.1), 24, dw - 8))
    h = int(np.clip(h * rng.uniform(0.9, 1.1), 24, dh - 8))
    src = cv2.resize(donor, (w, h), interpolation=cv2.INTER_AREA if donor.shape[1] > w else cv2.INTER_CUBIC)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (max(int(w * 0.46), 1), max(int(h * 0.48), 1)), 0, 0, 360, 255, -1)
    px = int(np.clip(cx + rng.integers(-4, 5), w // 2 + 2, dw - w // 2 - 2))
    py = int(np.clip(cy + rng.integers(-4, 5), h // 2 + 2, dh - h // 2 - 2))
    mode = cv2.NORMAL_CLONE if rng.random() < 0.5 else cv2.MIXED_CLONE
    try:
        return cv2.seamlessClone(src, dst, mask, (px, py), mode)
    except cv2.error:
        out = dst.copy()
        x0, y0 = px - w // 2, py - h // 2
        alpha = cv2.GaussianBlur(mask, (15, 15), 0).astype(np.float32)[..., None] / 255.0
        roi = out[y0:y0 + h, x0:x0 + w].astype(np.float32)
        out[y0:y0 + h, x0:x0 + w] = (alpha * src + (1 - alpha) * roi).astype(np.uint8)
        return out


def print_sim(img, rng, train):
    """Document-portrait look: JPEG, blur, tone shift, sensor noise. Flip only in training."""
    if train and rng.random() < 0.5:
        img = cv2.flip(img, 1)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15), 0, 255)
    img = np.clip(img + rng.normal(0, rng.uniform(0, 4), img.shape), 0, 255).astype(np.uint8)
    return jpeg(img, rng.integers(55, 96))


def build_portrait_manifest(lfw_dir, counts, out_root):
    """Face-centred 224 crops from LFW, split by identity. Writes manifest.csv."""
    import pandas as pd
    mani = out_root / "manifest.csv"
    if mani.exists():
        return pd.read_csv(mani)
    eng = FaceEngine(0.5)
    ids = lfw_identities(lfw_dir)
    names = list(ids)
    np.random.default_rng(SEED).shuffle(names)
    rows, have = [], {s: 0 for s in counts}
    for name in names:
        s = identity_split(name)
        for p in ids[name][:2]:
            if have[s] >= counts[s]:
                break
            img = read_bgr(p)
            f = eng.largest(img, embed=False)
            if f is None or f.bbox[2] - f.bbox[0] < 40:
                continue
            x1, y1, x2, y2 = f.bbox
            side = max(x2 - x1, y2 - y1) * 1.6
            crop = portrait_crop(img, f.bbox)
            out = out_root / "images" / s / f"{have[s]:05d}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), crop)
            rows.append(dict(path=str(out), label=-1, source="LFW", group_id=name, split=s,
                             face_w=(x2 - x1) * 224 / side, face_h=(y2 - y1) * 224 / side, src=str(p)))
            have[s] += 1
        if all(have[k] >= counts[k] for k in counts):
            break
    df = pd.DataFrame(rows)
    df.to_csv(mani, index=False)
    return df


def make_portrait_dataset(df, train, img_size=224):
    import torch
    from torch.utils.data import Dataset

    class PortraitTamperDataset(Dataset):
        """Even index = genuine (half of them self-pasted, so a seam alone is not evidence),
        odd index = photo swap (another identity's face pasted with seamlessClone)."""

        def __init__(self):
            self.recs = df.to_dict("records")

        def __len__(self):
            return 2 * len(self.recs)

        def sample(self, i):
            rng = np.random.default_rng(None if train else SEED * 100_000 + i)
            rec = self.recs[i // 2]
            img = read_bgr(rec["path"])
            label = i % 2
            if label == 1:
                j = int(rng.integers(len(self.recs)))
                while self.recs[j]["group_id"] == rec["group_id"]:
                    j = int(rng.integers(len(self.recs)))
                donor = read_bgr(self.recs[j]["path"])[42:182, 42:182]
                img = paste_face(img, donor, 112, 112, rec["face_w"], rec["face_h"], rng)
            elif rng.random() < 0.5:
                img = paste_face(img, img[42:182, 42:182].copy(), 112, 112, rec["face_w"], rec["face_h"], rng)
            return print_sim(img, rng, train), label

        def __getitem__(self, i):
            img, label = self.sample(i)
            if img_size != 224:
                img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
            x = to_chw(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), MEAN_IMNET, STD_IMNET)[0]
            return torch.from_numpy(x), label

    return PortraitTamperDataset()


def binary_metrics(y, s, thr=0.5):
    from sklearn.metrics import roc_auc_score, f1_score, roc_curve
    y, s = np.asarray(y), np.asarray(s)
    fpr, tpr, _ = roc_curve(y, s)
    return dict(auc=float(roc_auc_score(y, s)), accuracy=float(((s >= thr) == y).mean()),
                f1=float(f1_score(y, s >= thr)), tpr_at_1pct_fpr=float(np.interp(0.01, fpr, tpr)),
                tpr_at_10pct_fpr=float(np.interp(0.10, fpr, tpr)))


def thr_at_fpr(y, s, target):
    from sklearn.metrics import roc_curve
    fpr, _, thr = roc_curve(y, s)
    idx = max(int(np.searchsorted(fpr, target, side="right")) - 1, 0)
    return float(min(thr[idx], 1.0))


def predict(model, loader):
    import torch
    import torch.nn.functional as F
    model.eval()
    ys, ss, losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            losses.append(float(F.cross_entropy(logits, y)) * len(y))
            ss.append(torch.softmax(logits, 1)[:, 1].numpy())
            ys.append(y.numpy())
    y, s = np.concatenate(ys), np.concatenate(ss)
    return y, s, sum(losses) / len(y)


def fit_classifier(name, model, train_ds, val_ds, out_dir, epochs, batch, lr, wd=0.05, warmup=0.1,
                   label_smoothing=0.1, clip=1.0, resume=True, log=print):
    """Notebook fit() for CPU: AdamW + OneCycle, label smoothing, grad clip,
    best.pt by val AUC, last.pt every epoch (resume), history.json."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    wdir = out_dir / "weights"
    rdir = out_dir / "results"
    wdir.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)
    tl = DataLoader(train_ds, batch_size=batch, shuffle=True, drop_last=True, num_workers=0)
    vl = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tl), pct_start=warmup)
    start, best_auc, history = 0, -1.0, []
    last = wdir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best_auc, history = ck["epoch"] + 1, ck["best_auc"], ck["history"]
        log(f"{name}: resumed at epoch {start + 1}")
    for epoch in range(start, epochs):
        t0 = time.time()
        model.train()
        losses, correct, seen = [], 0, 0
        for x, y in tl:
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
            losses.append(loss.item())
            correct += int((logits.argmax(1) == y).sum())
            seen += len(y)
        yv, sv, vloss = predict(model, vl)
        m = binary_metrics(yv, sv)
        history.append(dict(epoch=epoch + 1, train_loss=float(np.mean(losses)), train_acc=correct / seen, val_loss=vloss,
                            val_auc=m["auc"], val_acc=m["accuracy"], val_f1=m["f1"], lr=float(sched.get_last_lr()[0]),
                            seconds=round(time.time() - t0, 1)))
        if m["auc"] > best_auc:
            best_auc = m["auc"]
            torch.save(model.state_dict(), wdir / "best.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch,
                        best_auc=best_auc, history=history), last)
        json.dump(history, open(rdir / "history.json", "w"), indent=2)
        h = history[-1]
        log(f"{name} epoch {h['epoch']}/{epochs}  train_loss {h['train_loss']:.4f}  train_acc {h['train_acc']:.3f}  "
            f"val_loss {h['val_loss']:.4f}  val_auc {h['val_auc']:.4f}  val_acc {h['val_acc']:.3f}  val_f1 {h['val_f1']:.3f}  "
            f"{h['seconds']}s{'  *best' if h['val_auc'] == best_auc else ''}")
    return history, best_auc


def export_onnx(model, path, input_shape):
    import torch
    model = model.eval()
    dummy = torch.randn(1, *input_shape)
    kw = dict(input_names=["input"], output_names=["logits"], dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
              opset_version=17)
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kw)
    sess = ort.InferenceSession(str(path), providers=PROVIDERS)
    x = torch.randn(4, *input_shape)
    with torch.no_grad():
        ref = model(x).numpy()
    return float(np.abs(ref - sess.run(None, {"input": x.numpy()})[0]).max())


# ---- plots ------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9})
    return plt


def plot_history(history, out, title):
    plt = _plt()
    e = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(e, [h["train_loss"] for h in history], marker="o", ms=3, label="train")
    ax[0].plot(e, [h["val_loss"] for h in history], marker="o", ms=3, label="validation")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(e, [h["train_acc"] for h in history], marker="o", ms=3, label="train")
    ax[1].plot(e, [h["val_acc"] for h in history], marker="o", ms=3, label="validation")
    ax[1].set(title="Accuracy", xlabel="epoch")
    ax[1].legend()
    best = max(history, key=lambda h: h["val_auc"])
    ax[2].plot(e, [h["val_auc"] for h in history], marker="o", ms=3, label="val AUC")
    ax[2].plot(e, [h["val_f1"] for h in history], marker="o", ms=3, label="val F1")
    ax[2].axvline(best["epoch"], ls="--", c="gray", lw=1)
    ax[2].annotate(f"best epoch {best['epoch']}\nAUC {best['val_auc']:.3f}", (best["epoch"], best["val_auc"]),
                   textcoords="offset points", xytext=(-70, -30), fontsize=8)
    ax[2].set(title="Validation AUC / F1", xlabel="epoch")
    ax[2].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_roc_pr(curves, out, title):
    from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4))
    for name, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, s):.3f})")
        p, r, _ = precision_recall_curve(y, s)
        ax[1].plot(r, p, label=f"{name} (AP {average_precision_score(y, s):.3f})")
    ax[0].plot([0, 1], [0, 1], ls="--", c="gray", lw=1)
    ax[0].set(title="ROC", xlabel="false positive rate", ylabel="true positive rate")
    ax[1].set(title="Precision-recall", xlabel="recall", ylabel="precision")
    ax[0].legend(loc="lower right")
    ax[1].legend(loc="lower left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_confusion(y, s, thr, out, title, labels=("genuine", "tampered")):
    from sklearn.metrics import confusion_matrix
    plt = _plt()
    cm = confusion_matrix(y, s >= thr)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}\n{v / cm[i].sum():.1%}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels, xlabel="predicted", ylabel="actual",
           title=f"{title}\nthreshold {thr:.3f}")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_score_hist(y, s, thr, out, title):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    bins = np.linspace(0, 1, 41)
    ax.hist(s[y == 0], bins=bins, alpha=0.6, label="genuine")
    ax.hist(s[y == 1], bins=bins, alpha=0.6, label="tampered")
    ax.axvline(thr, ls="--", c="k", lw=1, label=f"threshold {thr:.3f}")
    ax.set(title=title, xlabel="predicted P(tampered)", ylabel="count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_samples(ds, y, s, thr, out, title, n=16):
    plt = _plt()
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(y), size=min(n, len(y)), replace=False)
    cols = 8
    fig, axes = plt.subplots(int(math.ceil(len(idx) / cols)), cols, figsize=(cols * 1.6, 1.95 * math.ceil(len(idx) / cols)))
    for ax, i in zip(axes.ravel(), idx):
        img, label = ds.sample(int(i))
        pred = int(s[i] >= thr)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{'tampered' if label else 'genuine'} | p={s[i]:.2f}", fontsize=7, color="green" if pred == label else "red")
        ax.axis("off")
    for ax in axes.ravel()[len(idx):]:
        ax.axis("off")
    fig.suptitle(title + "  (green = correct, red = wrong)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ---- M2 stage 2 ---------------------------------------------------------------
def train_portrait(lfw_dir, model_name="resnet18", epochs=20, batch=32, lr=3e-4, counts=(1400, 400, 400),
                   threads=8, overfit_check=True, img_size=160, freeze=("conv1", "bn1", "layer1", "layer2")):
    import torch
    import pandas as pd
    import timm
    torch.set_num_threads(threads)
    seed_all()
    out = PATHS["portrait_dir"]
    (out / "config").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)
    rdir = out / "results"
    rdir.mkdir(parents=True, exist_ok=True)
    logf = open(rdir / "train_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    cfg = dict(experiment_name="portrait_photo_swap_stage2", model_name=model_name, pretrained="timm ImageNet-1k",
               num_classes=2, img_size=img_size, frozen=list(freeze), batch_size=batch, epochs=epochs, lr=lr, weight_decay=0.05,
               label_smoothing=0.1, warmup_pct=0.1, grad_clip=1.0, optimizer="AdamW", scheduler="OneCycleLR",
               seed=SEED, device="cpu", portraits=dict(zip(("train", "val", "test"), counts)),
               augmentation="flip, blur, tone shift, gaussian noise, JPEG 55-95",
               tamper="cv2.seamlessClone of a different identity's face (NORMAL/MIXED clone, +-10% size, +-4px offset); "
                      "half of genuine samples are self-pastes so a seam alone is not evidence")
    import yaml
    yaml.safe_dump(cfg, open(out / "config" / "portrait_config.yaml", "w"), sort_keys=False)

    log(f"== building portrait manifest from {lfw_dir}")
    df = build_portrait_manifest(lfw_dir, dict(zip(("train", "val", "test"), counts)), DATA_DIR / "portraits")
    df.to_csv(out / "data" / "manifest.csv", index=False)
    overlap = int((df.groupby("group_id").split.nunique() > 1).sum())
    log(f"portraits per split: {df.split.value_counts().to_dict()} | identities: {df.group_id.nunique()} | group overlap: {overlap}")
    assert overlap == 0
    ds = {s: make_portrait_dataset(df[df.split == s].reset_index(drop=True), s == "train", img_size) for s in ("train", "val", "test")}

    def build():
        m = timm.create_model(model_name, pretrained=True, num_classes=2)
        for n, p in m.named_parameters():
            if n.split(".")[0] in freeze:
                p.requires_grad = False
        return m

    if overfit_check:
        from torch.utils.data import DataLoader, Subset
        import torch.nn.functional as F
        m = build()
        sub = Subset(make_portrait_dataset(df[df.split == "train"].head(50).reset_index(drop=True), False, img_size), range(100))
        dl = DataLoader(sub, batch_size=25, shuffle=True)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
        for it in range(12):
            m.train()
            for x, y in dl:
                loss = F.cross_entropy(m(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
        yv, sv, _ = predict(m, DataLoader(sub, batch_size=50))
        acc = float(((sv >= 0.5) == yv).mean())
        log(f"overfit check (100 images, 12 passes): train accuracy {acc:.3f}, loss {_:.4f}")
        json.dump(dict(images=100, passes=12, accuracy=acc, loss=_), open(rdir / "overfit_check.json", "w"), indent=2)
        del m

    seed_all()
    model = build()
    history, best_auc = fit_classifier("portrait", model, ds["train"], ds["val"], out, epochs, batch, lr, log=log)

    # reload check
    from torch.utils.data import DataLoader
    model.load_state_dict(torch.load(out / "weights" / "best.pt", map_location="cpu"))
    yv, sv, _ = predict(model, DataLoader(ds["val"], batch_size=64))
    val = binary_metrics(yv, sv)
    log(f"reload check: best val AUC during training {best_auc:.4f} | after reload {val['auc']:.4f}")
    thr10, thr1 = thr_at_fpr(yv, sv, 0.10), thr_at_fpr(yv, sv, 0.01)

    # test split, once
    yt, st, _ = predict(model, DataLoader(ds["test"], batch_size=64))
    test = binary_metrics(yt, st)
    test.update(fnr_at_val_10pct_fpr_threshold=float((st[yt == 1] < thr10).mean()),
                actual_test_fpr_at_val_threshold=float((st[yt == 0] >= thr10).mean()))
    diff = export_onnx(model, out / "weights" / "best.onnx", (3, img_size, img_size))
    log(f"ONNX max abs diff vs PyTorch: {diff:.2e}")
    best = max(history, key=lambda h: h["val_auc"])
    metrics = dict(val=val, test_heldout_identities=test, onnx_max_abs_diff=diff, best_epoch=best["epoch"],
                   epochs_run=len(history))
    json.dump(metrics, open(rdir / "metrics.json", "w"), indent=2)
    json.dump(dict(default_threshold=0.5, thr_fpr_10pct=thr10, thr_fpr_1pct=thr1, img_size=img_size), open(out / "config" / "thresholds.json", "w"), indent=2)
    json.dump(dict(
        model=f"{model_name} (timm, ImageNet-1k pretrained) portrait photo-swap detector",
        stage="M2 stage 2: document-portrait adaptation", input_shape=[1, 3, img_size, img_size], normalisation="ImageNet mean/std",
        split_strategy=dict(method="group split by identity (md5 70/15/15)", **df.split.value_counts().to_dict(), group_overlap=overlap),
        samples_per_epoch=dict(train=len(ds["train"]), val=len(ds["val"]), test=len(ds["test"])),
        training_config=cfg,
        data="LFW portraits; tampered class is built in the dataloader with cv2.seamlessClone (nothing saved to disk)",
        known_limitation="Photo swaps are generated with seamlessClone; real-world swaps may use other editing tools.",
        artifacts=dict(pytorch_weights="weights/best.pt", onnx_model="weights/best.onnx"),
    ), open(out / "config" / "model_card.json", "w"), indent=2)

    plot_history(history, rdir / "training_curves.png", f"Portrait photo-swap detector ({model_name}) - training")
    plot_roc_pr({"validation": (yv, sv), "test": (yt, st)}, rdir / "roc_pr.png", "Portrait photo-swap detector")
    plot_confusion(yt, st, thr10, rdir / "confusion_test.png", "Test set")
    plot_confusion(yv, sv, thr10, rdir / "confusion_val.png", "Validation set")
    plot_score_hist(yt, st, thr10, rdir / "score_hist_test.png", "Test score distribution")
    plot_samples(ds["val"], yv, sv, thr10, rdir / "samples_val.png", "Validation samples")
    plot_samples(ds["test"], yt, st, thr10, rdir / "samples_test.png", "Test samples")
    log(json.dumps(metrics, indent=2))
    return metrics


# ---- M3 text-tamper classifier ----------------------------------------------
TEXT_FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_TRIPLEX,
              cv2.FONT_HERSHEY_COMPLEX]
FIELD_PREFIX = ["Surname: ", "Given names: ", "Passport No: ", "Nationality: ", "Date of birth: ", "Date of expiry: ",
                "Place of birth: ", "Authority: ", ""]


def letterbox_field(img, W=256, H=128):
    canvas = np.full((H, W, 3), 127, np.uint8)
    h, w = img.shape[:2]
    if h < 1 or w < 1:
        return canvas
    s = min(W / w, H / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    canvas[(H - nh) // 2:(H - nh) // 2 + nh, (W - nw) // 2:(W - nw) // 2 + nw] = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return canvas


def random_field_text(rng, names):
    kind = int(rng.integers(0, 5))
    if kind == 0:
        t = names[int(rng.integers(len(names)))].upper().replace("_", " ")
    elif kind == 1:
        t = "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ"), 1)) + "".join(str(d) for d in rng.integers(0, 10, int(rng.integers(6, 9))))
    elif kind == 2:
        t = fmt_date(f"{int(rng.integers(0, 100)):02d}{int(rng.integers(1, 13)):02d}{int(rng.integers(1, 29)):02d}")
    elif kind == 3:
        t = str(rng.choice(COUNTRIES)) + "   Sex: " + str(rng.choice(["M", "F"]))
    else:
        t = "".join(str(d) for d in rng.integers(0, 10, int(rng.integers(4, 12))))
    return str(rng.choice(FIELD_PREFIX)) + t


def render_field(text, rng, tamper):
    """Render one printed field. If tamper: re-print 1-2 characters with altered font/scale/weight/colour/offset
    (the way FCD simulates forged characters). Genuine crops sometimes get an identical re-print, so an
    erase-and-redraw alone is not evidence."""
    font = TEXT_FONTS[int(rng.integers(len(TEXT_FONTS)))]
    scale = float(rng.uniform(0.7, 1.2)) * (1.6 if font == cv2.FONT_HERSHEY_PLAIN else 1.0)
    thick = int(rng.integers(1, 3))
    color = tuple(int(v) for v in rng.integers(10, 70, 3))
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    pad = int(rng.integers(6, 14))
    H, W = th + base + 2 * pad, tw + 2 * pad
    bg = np.array([rng.integers(210, 250), rng.integers(210, 250), rng.integers(205, 250)], np.uint8)
    img = np.empty((H, W, 3), np.uint8)
    img[:] = bg
    if rng.random() < 0.5:
        c = tuple(int(v) for v in np.clip(bg.astype(int) - rng.integers(8, 25, 3), 0, 255))
        y0 = int(rng.integers(0, H))
        cv2.line(img, (0, y0), (W, int(rng.integers(0, H))), c, 1)
    org = (pad, pad + th)
    cv2.putText(img, text, org, font, scale, color, thick, cv2.LINE_AA)
    # candidate positions: alphanumeric chars after the label
    start = text.find(": ") + 2 if ": " in text else 0
    pos = [i for i in range(start, len(text)) if text[i].isalnum()]
    redraw = tamper or rng.random() < 0.3
    if redraw and pos:
        for i in rng.choice(pos, size=min(len(pos), 1 + int(tamper and rng.random() < 0.4)), replace=False):
            x0 = pad + cv2.getTextSize(text[:i], font, scale, thick)[0][0]
            cw = cv2.getTextSize(text[i], font, scale, thick)[0][0]
            cv2.rectangle(img, (x0 - 1, 1), (x0 + cw + 1, H - 2), tuple(int(v) for v in bg), -1)
            ch, f2, s2, t2, col2, dy, dx = text[i], font, scale, thick, color, 0, 0
            if tamper:
                if text[i].isdigit():
                    ch = str((int(text[i]) + int(rng.integers(1, 10))) % 10)
                elif rng.random() < 0.7:
                    ch = str(rng.choice(list("ABCDEFGHIJKLMNOPRSTUVWXYZ")))
                change = rng.choice(["font", "scale", "weight", "colour", "offset"], size=int(rng.integers(1, 3)), replace=False)
                if "font" in change:
                    f2 = TEXT_FONTS[(TEXT_FONTS.index(font) + int(rng.integers(1, len(TEXT_FONTS)))) % len(TEXT_FONTS)]
                if "scale" in change:
                    s2 = scale * float(rng.choice([rng.uniform(0.82, 0.93), rng.uniform(1.07, 1.18)]))
                if "weight" in change:
                    t2 = 1 if thick == 2 else 2
                if "colour" in change:
                    col2 = tuple(int(np.clip(v + rng.integers(-45, 46), 0, 120)) for v in color)
                if "offset" in change:
                    dy, dx = int(rng.integers(-3, 4)), int(rng.integers(-2, 3))
            cv2.putText(img, ch, (x0 + dx, org[1] + dy), f2, s2, col2, t2, cv2.LINE_AA)
    # print + scan
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.normal(0, rng.uniform(1, 4), img.shape), 0, 255).astype(np.uint8)
    return letterbox_field(jpeg(img, rng.integers(60, 96)))


def make_text_dataset(n, names, split, train):
    import torch
    from torch.utils.data import Dataset
    base = {"train": 1_000_000, "val": 2_000_000, "test": 3_000_000}[split]

    class TextTamperDataset(Dataset):
        def __len__(self):
            return n

        def sample(self, i):
            rng = np.random.default_rng(None if train else base + i)
            label = i % 2
            return render_field(random_field_text(rng, names), rng, bool(label)), label

        def __getitem__(self, i):
            img, label = self.sample(i)
            x = to_chw(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), MEAN_IMNET, STD_IMNET)[0]
            return torch.from_numpy(x), label

    return TextTamperDataset()


def train_text(model_name="resnet18", epochs=8, batch=32, lr=5e-4, counts=(2400, 600, 600), threads=6,
               freeze=("conv1", "bn1", "layer1")):
    import torch
    import timm
    import yaml
    from torch.utils.data import DataLoader
    torch.set_num_threads(threads)
    seed_all()
    out = PATHS["text_dir"]
    for d in ("config", "results", "weights"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rdir = out / "results"
    logf = open(rdir / "train_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    # names split by identity so no surname string is shared across splits
    allnames = sorted(lfw_identities(PATHS["lfw_dir"]))
    names = {s: [n for n in allnames if identity_split(n) == s] for s in ("train", "val", "test")}
    cfg = dict(experiment_name="text_field_tamper", model_name=model_name, pretrained="timm ImageNet-1k", num_classes=2,
               input="3x128x256 letterboxed field crop", batch_size=batch, epochs=epochs, lr=lr, weight_decay=0.05,
               label_smoothing=0.1, warmup_pct=0.1, grad_clip=1.0, optimizer="AdamW", scheduler="OneCycleLR", frozen=list(freeze),
               seed=SEED, device="cpu", samples=dict(zip(("train", "val", "test"), counts)),
               tamper="1-2 characters re-printed with changed font / scale / stroke weight / ink colour / offset (FCD-style)",
               augmentation="background lines, blur, tone, sensor noise, JPEG 60-95; 30% of genuine crops get an identical re-print")
    yaml.safe_dump(cfg, open(out / "config" / "text_config.yaml", "w"), sort_keys=False)
    ds = {s: make_text_dataset(c, names[s], s, s == "train") for s, c in zip(("train", "val", "test"), counts)}
    log(f"text crops per split: {dict(zip(('train', 'val', 'test'), counts))} | name pools: "
        f"{ {s: len(v) for s, v in names.items()} }")
    seed_all()
    model = timm.create_model(model_name, pretrained=True, num_classes=2)
    for n_, p in model.named_parameters():
        if n_.split(".")[0] in freeze:
            p.requires_grad = False
    history, best_auc = fit_classifier("text", model, ds["train"], ds["val"], out, epochs, batch, lr, log=log)
    model.load_state_dict(torch.load(out / "weights" / "best.pt", map_location="cpu"))
    yv, sv, _ = predict(model, DataLoader(ds["val"], batch_size=64))
    val = binary_metrics(yv, sv)
    log(f"reload check: best val AUC during training {best_auc:.4f} | after reload {val['auc']:.4f}")
    thr10, thr1 = thr_at_fpr(yv, sv, 0.10), thr_at_fpr(yv, sv, 0.01)
    yt, st, _ = predict(model, DataLoader(ds["test"], batch_size=64))
    test = binary_metrics(yt, st)
    diff = export_onnx(model, out / "weights" / "best.onnx", (3, 128, 256))
    log(f"ONNX max abs diff vs PyTorch: {diff:.2e}")
    best = max(history, key=lambda h: h["val_auc"])
    metrics = dict(val=val, test=test, onnx_max_abs_diff=diff, best_epoch=best["epoch"], epochs_run=len(history))
    json.dump(metrics, open(rdir / "metrics.json", "w"), indent=2)
    json.dump(dict(default_threshold=0.5, thr_fpr_10pct=thr10, thr_fpr_1pct=thr1), open(out / "config" / "thresholds.json", "w"), indent=2)
    json.dump(dict(model=f"{model_name} text-field tamper classifier", input_shape=[1, 3, 128, 256], normalisation="ImageNet mean/std",
                   split_strategy="name strings split by LFW identity (md5 70/15/15); val/test crops are fixed by seed",
                   training_config=cfg, known_limitation="Forged characters are simulated by re-printing; real forgeries may differ.",
                   artifacts=dict(pytorch_weights="weights/best.pt", onnx_model="weights/best.onnx")),
              open(out / "config" / "model_card.json", "w"), indent=2)
    plot_history(history, rdir / "training_curves.png", f"Text-field tamper classifier ({model_name}) - training")
    plot_roc_pr({"validation": (yv, sv), "test": (yt, st)}, rdir / "roc_pr.png", "Text-field tamper classifier")
    plot_confusion(yt, st, thr10, rdir / "confusion_test.png", "Test set")
    plot_score_hist(yt, st, thr10, rdir / "score_hist_test.png", "Test score distribution")
    plot_samples(ds["test"], yt, st, thr10, rdir / "samples_test.png", "Test samples", n=16)
    log(json.dumps(metrics, indent=2))
    return metrics


# ---- M5 fusion ---------------------------------------------------------------
COUNTRIES = ["UTO", "IND", "GBR", "CAN", "AUS", "IRL", "PAK", "JPN", "KOR", "USA"]


def mrz_td3(surname, given, doc_no, nat, dob, sex, exp, personal_no):
    l1 = ("P<" + nat + surname.replace(" ", "<") + "<<" + given.replace(" ", "<")).ljust(44, "<")[:44]
    pn = personal_no.ljust(14, "<")[:14]
    l2 = doc_no.ljust(9, "<") + str(check_digit(doc_no.ljust(9, "<"))) + nat + dob + str(check_digit(dob)) + sex + exp \
        + str(check_digit(exp)) + pn + str(check_digit(pn))
    comp = l2[0:10] + l2[13:20] + l2[21:43]
    return l1, l2 + str(check_digit(comp))


def fmt_date(yymmdd):
    y, m, d = int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:])
    return f"{d:02d} {list(MONTHS)[m - 1]} {1900 + y if y > 30 else 2000 + y}"


def render_document(portrait, fields, l1, l2, rng):
    """Synthetic passport data page (1000x700) with portrait, printed fields and a TD3 MRZ."""
    bg = np.array([rng.integers(215, 250), rng.integers(215, 250), rng.integers(215, 250)], np.uint8)
    doc = np.empty((700, 1000, 3), np.uint8)
    doc[:] = bg
    for k in range(6):   # guilloche-like background lines
        c = tuple(int(v) for v in np.clip(bg.astype(int) - rng.integers(10, 30, 3), 0, 255))
        pts = np.array([[x, int(350 + 120 * math.sin(x / (40 + 15 * k) + k))] for x in range(0, 1000, 8)], np.int32)
        cv2.polylines(doc, [pts], False, c, 1)
    F, M = cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN
    cv2.putText(doc, f"PASSPORT   {fields['country']}", (40, 70), F, 1.1, (60, 40, 30), 2)
    doc[110:410, 40:290] = cv2.resize(portrait, (250, 300), interpolation=cv2.INTER_AREA)
    lines = [f"Surname: {fields['surname']}", f"Given names: {fields['given']}", f"Passport No: {fields['doc_no']}",
             f"Nationality: {fields['nat']}   Sex: {fields['sex']}", f"Date of birth: {fields['dob_text']}",
             f"Date of expiry: {fields['exp_text']}"]
    for i, t in enumerate(lines):
        cv2.putText(doc, t, (320, 150 + i * 46), F, 0.85, (30, 30, 30), 2)
    cv2.putText(doc, l1, (25, 590), M, 1.65, (0, 0, 0), 2)
    cv2.putText(doc, l2, (25, 640), M, 1.65, (0, 0, 0), 2)
    # scan look: slight rotation, blur, noise, JPEG
    M2 = cv2.getRotationMatrix2D((500, 350), rng.uniform(-0.5, 0.5), 1.0)
    doc = cv2.warpAffine(doc, M2, (1000, 700), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.15:
        doc = cv2.GaussianBlur(doc, (3, 3), 0)
    doc = np.clip(doc + rng.normal(0, rng.uniform(1, 2.5), doc.shape), 0, 255).astype(np.uint8)
    return jpeg(doc, rng.integers(80, 96))


def selfie_aug(img, rng):
    M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), rng.uniform(-10, 10), rng.uniform(0.95, 1.1))
    img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
    return jpeg(img, rng.integers(60, 92))


SCENARIOS = ["genuine", "impostor", "photo_swap", "mrz_tamper", "printed_tamper"]
SCENARIO_P = [0.45, 0.17, 0.16, 0.11, 0.11]


def build_composite(names, ids, eng, rng):
    """One screening case built at load time from LFW identities (fusion composites)."""
    a = names[int(rng.integers(len(names)))]
    b = names[int(rng.integers(len(names)))]
    while b == a:
        b = names[int(rng.integers(len(names)))]
    scenario = str(rng.choice(SCENARIOS, p=SCENARIO_P))
    img_a = read_bgr(ids[a][0])
    fa = eng.largest(img_a, embed=False)
    if fa is None:
        return None
    portrait = portrait_crop(img_a, fa.bbox, out=224, margin=0.9)
    if scenario == "photo_swap":
        img_b = read_bgr(ids[b][0])
        fb = eng.largest(img_b, embed=False)
        if fb is None:
            return None
        donor = portrait_crop(img_b, fb.bbox, out=224, margin=0.9)
        fw = (fa.bbox[2] - fa.bbox[0]) * 224 / (max(fa.bbox[2] - fa.bbox[0], fa.bbox[3] - fa.bbox[1]) * 1.9)
        portrait = paste_face(portrait, donor[50:174, 50:174], 112, 112, fw, fw * 1.2, rng)
        selfie = selfie_aug(read_bgr(ids[b][1]), rng)
    elif scenario == "impostor":
        selfie = selfie_aug(read_bgr(ids[b][1]), rng)
    else:
        selfie = selfie_aug(read_bgr(ids[a][1]), rng)
    parts = a.upper().split("_")
    given, surname = parts[0], " ".join(parts[1:]) or parts[0]
    nat = str(rng.choice(COUNTRIES))
    doc_no = "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ"), 1)) + "".join(str(d) for d in rng.integers(0, 10, 7))
    y, m, d = int(rng.integers(50, 100)), int(rng.integers(1, 13)), int(rng.integers(1, 29))
    dob = f"{y:02d}{m:02d}{d:02d}"
    ey, em, ed = int(rng.integers(26, 36)), int(rng.integers(1, 13)), int(rng.integers(1, 29))
    exp = f"{ey:02d}{em:02d}{ed:02d}"
    sex = str(rng.choice(["M", "F"]))
    personal_no = "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ0123456789"), int(rng.integers(10, 13))))
    l1, l2 = mrz_td3(surname, given, doc_no, nat, dob, sex, exp, personal_no)
    fields = dict(country=nat, surname=surname, given=given, doc_no=doc_no, nat=nat, sex=sex,
                  dob_text=fmt_date(dob), exp_text=fmt_date(exp))
    if scenario == "mrz_tamper":      # change a date digit in the MRZ without fixing the check digit
        pos = int(rng.choice([13 + int(rng.integers(0, 6)), 21 + int(rng.integers(0, 6))]))
        new = str((int(l2[pos]) + int(rng.integers(1, 9))) % 10)
        l2 = l2[:pos] + new + l2[pos + 1:]
    elif scenario == "printed_tamper":  # printed fields edited, MRZ left as issued
        fields["dob_text"] = fmt_date(f"{(y + int(rng.integers(1, 9))) % 100:02d}{m:02d}{d:02d}")
        fields["doc_no"] = doc_no[0] + "".join(str(d) for d in rng.integers(0, 10, 7))
        if rng.random() < 0.5:
            fields["exp_text"] = fmt_date(f"{(ey + int(rng.integers(1, 6))) % 100:02d}{em:02d}{ed:02d}")
    doc = render_document(portrait, fields, l1, l2, rng)
    return doc, selfie, scenario, int(scenario != "genuine")


def build_fusion_features(screener, split, n, csv_path, seed_offset, log=print):
    import pandas as pd
    ids = {k: v for k, v in lfw_identities(PATHS["lfw_dir"]).items() if len(v) >= 2 and identity_split(k) == split}
    names = sorted(ids)
    done = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    rows = done.to_dict("records") if len(done) else []
    k = len(rows)
    t0 = time.time()
    while len(rows) < n:
        rng = np.random.default_rng(seed_offset + k)
        k += 1
        built = build_composite(names, ids, screener.face, rng)
        if built is None:
            continue
        doc, selfie, scenario, label = built
        feats, ev, doc_face, _ = screener.analyse_document(doc)
        cos, _, sface = screener.match_faces(doc, selfie, face_a=doc_face)
        dfp = screener.deepfake.prob(selfie, sface) if (screener.deepfake is not None and sface is not None) else float("nan")
        feats.update(face_cosine=cos, selfie_face_found=int(sface is not None), deepfake_prob=dfp)
        rows.append(dict(composite_id=f"{split}_{k}", split=split, scenario=scenario, label=label,
                         **{f: feats.get(f, float("nan")) for f in FEATURES}))
        if len(rows) % 25 == 0:
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            log(f"  fusion composites {split}: {len(rows)}/{n}  ({time.time() - t0:.0f}s)")
    out = pd.DataFrame(rows)
    out.to_csv(csv_path, index=False)
    return out


def train_fusion(n_train=600, n_test=300):
    import pandas as pd
    import lightgbm as lgb
    import joblib
    from sklearn.model_selection import StratifiedKFold
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
    from sklearn.calibration import calibration_curve
    out = PATHS["fusion_dir"]
    rdir = out / "results"
    rdir.mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)
    logf = open(rdir / "train_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    # base-model outputs on validation identities train the fusion; test identities evaluate it
    for p in (PATHS["fusion_model"], out / "calibrator.pkl"):
        if p.exists():
            p.unlink()
    screener = Screener()
    log(f"base models: {json.dumps(screener.info()['models'])}")
    tr = build_fusion_features(screener, "val", n_train, out / "data" / "features_train.csv", 10_000, log)
    te = build_fusion_features(screener, "test", n_test, out / "data" / "features_test.csv", 20_000, log)
    log(f"train composites: {tr.scenario.value_counts().to_dict()}")
    log(f"test composites:  {te.scenario.value_counts().to_dict()}")

    feats = [f for f in FEATURES if tr[f].notna().any()]
    LGB = dict(objective="binary", num_leaves=15, learning_rate=0.05, n_estimators=400, min_child_samples=5, subsample=0.9,
               subsample_freq=1, colsample_bytree=0.9, random_state=SEED, verbose=-1)
    X_tr, y_tr = tr[feats].astype(float), tr["label"].values
    X_te, y_te = te[feats].astype(float), te["label"].values
    oof, iters, fold_auc = np.zeros(len(X_tr)), [], []
    for f_i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr)):
        m = lgb.LGBMClassifier(**LGB)
        m.fit(X_tr.iloc[a], y_tr[a], eval_set=[(X_tr.iloc[b], y_tr[b])], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(30, verbose=False)])
        oof[b] = m.predict_proba(X_tr.iloc[b])[:, 1]
        iters.append(m.best_iteration_ or LGB["n_estimators"])
        fold_auc.append(float(roc_auc_score(y_tr[b], oof[b])))
        log(f"fold {f_i + 1}: AUC {fold_auc[-1]:.4f}  trees {iters[-1]}")
    n_trees = max(int(np.mean(iters)), 20)
    final = lgb.LGBMClassifier(**{**LGB, "n_estimators": n_trees}).fit(X_tr, y_tr)
    pc = np.clip(oof, 1e-6, 1 - 1e-6)
    if len(y_tr) >= 1000:
        cal = IsotonicRegression(out_of_bounds="clip").fit(pc, y_tr)
        apply = lambda p: cal.predict(np.clip(p, 1e-6, 1 - 1e-6))
    else:
        cal = LogisticRegression().fit(np.log(pc / (1 - pc)).reshape(-1, 1), y_tr)
        apply = lambda p: cal.predict_proba(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1))[:, 1]
    cal_oof = apply(oof)
    OP = dict(review=float(np.quantile(cal_oof[y_tr == 0], 0.90)), reject=float(np.quantile(cal_oof[y_tr == 0], 0.99)))
    p_te = apply(final.predict_proba(X_te)[:, 1])
    metrics = dict(cv_auc=float(roc_auc_score(y_tr, oof)), cv_fold_auc=fold_auc, test_auc=float(roc_auc_score(y_te, p_te)),
                   test_brier=float(brier_score_loss(y_te, p_te)),
                   tpr_at_review=float((p_te[y_te == 1] >= OP["review"]).mean()), fpr_at_review=float((p_te[y_te == 0] >= OP["review"]).mean()),
                   tpr_at_reject=float((p_te[y_te == 1] >= OP["reject"]).mean()), fpr_at_reject=float((p_te[y_te == 0] >= OP["reject"]).mean()),
                   detection_rate_by_scenario_at_review={s: float((p_te[te.scenario.values == s] >= OP["review"]).mean())
                                                         for s in SCENARIOS if (te.scenario == s).any()},
                   calibrator="isotonic" if isinstance(cal, IsotonicRegression) else "platt", trees=n_trees,
                   n_train=len(X_tr), n_test=len(X_te), features=feats)
    GROUPS = {"M1_yolo": ["yolo_max_conf", "yolo_num_boxes", "yolo_boxes_in_mrz"],
              "M2_photo": ["photo_tamper_prob", "photo_splice_prob"],
              "M3_rules": ["mrz_legible", "mrz_checkdigit_fail_count", "mrz_printed_mismatch_count"],
              "M3_text_classifier": ["text_tamper_max_prob", "text_tamper_mean_prob"],
              "M4_face": ["face_cosine", "doc_face_found", "selfie_face_found"]}
    ablation = {}
    for g, cols in GROUPS.items():
        if not any(c in feats for c in cols):
            continue
        keep = [f for f in feats if f not in cols]
        a = lgb.LGBMClassifier(**{**LGB, "n_estimators": n_trees}).fit(X_tr[keep], y_tr)
        ablation[g] = float(roc_auc_score(y_te, a.predict_proba(X_te[keep])[:, 1]))
    metrics["test_auc_without_module"] = ablation
    final.booster_.save_model(str(PATHS["fusion_model"]))
    joblib.dump(cal, out / "calibrator.pkl")
    json.dump(dict(review=OP["review"], reject=OP["reject"], features=feats,
                   note="review = 10% FPR, reject = 1% FPR on out-of-fold genuine composites"),
              open(PATHS["fusion_thresholds"], "w"), indent=2)
    json.dump(metrics, open(rdir / "metrics.json", "w"), indent=2)
    json.dump(dict(model="LightGBM fusion (binary log-loss) + probability calibration", params=LGB,
                   cv="5-fold stratified, early stopping 30", features=feats,
                   training_data=f"{n_train} screening composites from validation identities (base-model outputs only)",
                   test_data=f"{n_test} composites from held-out test identities",
                   scenarios=dict(zip(SCENARIOS, SCENARIO_P)),
                   composites="Passport data pages rendered at load time with LFW portraits, TD3 MRZ with ICAO check digits; "
                              "selfies are other LFW images of the same (genuine) or another (impostor) person",
                   operating_points=OP), open(out / "model_card.json", "w"), indent=2)

    # plots
    plt = _plt()
    plot_roc_pr({"5-fold CV (train)": (y_tr, cal_oof), "test": (y_te, p_te)}, rdir / "roc_pr.png", "Fusion model")
    plot_confusion(y_te, p_te, OP["review"], rdir / "confusion_test_review.png", "Test, review threshold", ("genuine", "fraud"))
    plot_confusion(y_te, p_te, OP["reject"], rdir / "confusion_test_reject.png", "Test, reject threshold", ("genuine", "fraud"))
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    fp, mp = calibration_curve(y_te, p_te, n_bins=8, strategy="quantile")
    ax[0].plot(mp, fp, marker="o")
    ax[0].plot([0, 1], [0, 1], ls="--", c="gray")
    ax[0].set(title="Reliability (test)", xlabel="predicted fraud probability", ylabel="observed fraud rate")
    imp = pd.Series(final.booster_.feature_importance("gain"), index=feats).sort_values()
    ax[1].barh(imp.index, imp.values)
    ax[1].set(title="Feature importance (gain)")
    ab = pd.Series(ablation).sort_values()
    ax[2].barh(ab.index, ab.values, color="tab:orange")
    ax[2].axvline(metrics["test_auc"], ls="--", c="k", lw=1, label=f"all modules {metrics['test_auc']:.3f}")
    ax[2].set(title="Test AUC without each module", xlim=(max(0.5, ab.min() - 0.05), 1.0))
    ax[2].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(rdir / "calibration_importance_ablation.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for s in SCENARIOS:
        v = p_te[te.scenario.values == s]
        if len(v):
            ax.hist(v, bins=np.linspace(0, 1, 26), alpha=0.55, label=f"{s} ({len(v)})")
    ax.axvline(OP["review"], ls="--", c="k", lw=1, label="review")
    ax.axvline(OP["reject"], ls=":", c="k", lw=1, label="reject")
    ax.set(title="Test fraud probability by scenario", xlabel="calibrated fraud probability", ylabel="count")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(rdir / "scores_by_scenario.png")
    plt.close(fig)
    # example composites
    ids = {k: v for k, v in lfw_identities(PATHS["lfw_dir"]).items() if len(v) >= 2 and identity_split(k) == "test"}
    names = sorted(ids)
    fig, axes = plt.subplots(2, 5, figsize=(16, 5.2))
    shown, k = {}, 0
    while len(shown) < 5 and k < 400:
        built = build_composite(names, ids, screener.face, np.random.default_rng(777 + k))
        k += 1
        if built is not None and built[2] not in shown:
            shown[built[2]] = built
    for i, s in enumerate(SCENARIOS):
        if s in shown:
            doc, selfie, _, _ = shown[s]
            axes[0, i].imshow(cv2.cvtColor(doc, cv2.COLOR_BGR2RGB))
            axes[1, i].imshow(cv2.cvtColor(selfie, cv2.COLOR_BGR2RGB))
            axes[0, i].set_title(s, fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    fig.suptitle("Fusion composites: document (top) and selfie (bottom) per scenario")
    fig.tight_layout()
    fig.savefig(rdir / "composite_examples.png")
    plt.close(fig)
    log(json.dumps(metrics, indent=2))
    return metrics


# ============================================================================
# 9c. IDSecure front-end API (frontend/ Next.js app) on top of the Screener
#     Same routes and response shapes as frontend/services/api.ts expects.
#     Storage: one JSON file + uploaded files under storage/ (no database needed).
# ============================================================================
STORE_DIR = ROOT / "storage"
ROLES = ("Administrator", "Verification Officer", "Reviewer")
DEMO_PASSWORD = "IdSecure@2026"
MODEL_PLOTS = {
    "fcd_yolo": [],
    "vit_casia2": [],
    "portrait_tamper": ["training_curves.png", "roc_pr.png", "confusion_test.png", "score_hist_test.png", "samples_test.png"],
    "fusion": ["roc_pr.png", "calibration_importance_ablation.png", "scores_by_scenario.png", "confusion_test_review.png",
               "composite_examples.png"],
    "face": ["roc.png"],
    "text_tamper": ["training_curves.png", "roc_pr.png", "confusion_test.png", "samples_test.png"],
}


def _now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _hash_pw(pw, salt=None):
    import os
    salt = salt or os.urandom(16).hex()
    return salt + "$" + hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 100_000).hex()


def _check_pw(pw, stored):
    salt = stored.split("$", 1)[0]
    return _hash_pw(pw, salt) == stored


class AppStore:
    """Tiny JSON-file store for users, sessions, documents, cases and audit logs."""

    def __init__(self, path=STORE_DIR / "store.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        (STORE_DIR / "uploads").mkdir(exist_ok=True)
        (STORE_DIR / "annotated").mkdir(exist_ok=True)
        (STORE_DIR / "reports").mkdir(exist_ok=True)
        self.lock = threading.RLock()
        if self.path.exists():
            self.d = json.loads(self.path.read_text(encoding="utf-8"))
            self._migrate()
        else:
            self.d = dict(users=[], sessions={}, documents={}, cases=[], audit=[], settings=dict(retention_days=90), next_id=1)
            for email, name, role in (("officer@idsecure.gov.in", "Verification Officer", "Verification Officer"),
                                      ("reviewer@idsecure.gov.in", "Senior Reviewer", "Reviewer"),
                                      ("admin@idsecure.gov.in", "System Administrator", "Administrator")):
                self.add_user(email, name, DEMO_PASSWORD, role)
            self.save()

    def _migrate(self):
        """Older stores used one-step officer reviews; map them onto the officer -> reviewer workflow."""
        old = {"PENDING": "DRAFT", "APPROVED_FOR_SCREENING": "APPROVED", "FLAGGED_FOR_ESCALATION": "AWAITING_REVIEW",
               "REJECTED_QUALITY": "REJECTED"}
        names = {u["id"]: u["full_name"] for u in self.d["users"]}
        changed = False
        for c in self.d["cases"]:
            if c.get("review_status") in old:
                c["review_status"] = old[c["review_status"]]
                changed = True
            if "created_by_name" not in c:
                c["created_by_name"] = names.get(c.get("created_by"), "Unknown officer")
                changed = True
            for r in c.get("reviews", []):
                if "action" not in r:
                    r["action"] = old.get(r.get("decision"), r.get("decision"))
                    if r["action"] == "AWAITING_REVIEW":
                        r["action"] = "SUBMITTED"
                    r["decision"] = r["action"]
                    r.setdefault("actor_role", "Verification Officer")
                    changed = True
        if changed:
            self.save()

    def save(self):
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.d, indent=1, default=str), encoding="utf-8")
            tmp.replace(self.path)

    def new_id(self):
        self.d["next_id"] += 1
        return self.d["next_id"] - 1

    def add_user(self, email, name, pw, role):
        u = dict(id=self.new_id(), email=email.strip().lower(), full_name=name, role=role, is_active=True,
                 created_at=_now(), password_hash=_hash_pw(pw))
        self.d["users"].append(u)
        return u

    @staticmethod
    def public(u):
        return {k: u[k] for k in ("id", "email", "full_name", "role", "is_active", "created_at")}

    def audit(self, user, action, rtype, rid=None, details=None):
        with self.lock:
            self.d["audit"].insert(0, dict(id=self.new_id(), user_id=user and user["id"], user_email=user and user["email"],
                                           action=action, resource_type=rtype, resource_id=rid, details=details, created_at=_now()))
            del self.d["audit"][1000:]
            self.save()

    def case(self, key):
        for c in self.d["cases"]:
            if c["case_code"] == key or str(c["id"]) == str(key):
                return c
        return None


def quality_metrics(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = dict(width=int(img.shape[1]), height=int(img.shape[0]), sharpness_laplacian_var=round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1),
             brightness_mean=round(float(g.mean()), 1), contrast_std=round(float(g.std()), 1))
    issues = []
    if min(img.shape[:2]) < 400:
        issues.append("Low resolution (shorter side < 400 px)")
    if m["sharpness_laplacian_var"] < 40:
        issues.append("Image looks blurred")
    if m["brightness_mean"] < 50:
        issues.append("Image too dark")
    if m["brightness_mean"] > 235:
        issues.append("Image overexposed")
    return dict(quality_ok=not issues, quality_issues=issues, metrics=m)


def mrz_check_details(line2, length):
    """Expected vs computed ICAO 9303 check digits for the front end."""
    if not line2:
        return {}
    l2 = line2

    def item(field, chk, numeric):
        f = fix_digits(field) if numeric else field
        comp = str(check_digit(f))
        exp = fix_digits(chk)
        return dict(expected=exp, computed=comp, valid=exp == comp)

    out = dict(document_number=item(l2[0:9], l2[9], False), date_of_birth=item(l2[13:19], l2[19], True),
               expiry_date=item(l2[21:27], l2[27], True))
    if length == 44:
        pn = l2[28:42]
        out["personal_number"] = dict(expected=fix_digits(l2[42]), computed="<" if set(pn) == {"<"} else str(check_digit(pn)),
                                      valid=bool(l2[42] in "<0") if set(pn) == {"<"} else fix_digits(l2[42]) == str(check_digit(pn)))
        comp = l2[0:9] + fix_digits(l2[9]) + fix_digits(l2[13:19]) + fix_digits(l2[19]) + fix_digits(l2[21:27]) + fix_digits(l2[27]) + pn + fix_digits(l2[42])
        out["composite"] = dict(expected=fix_digits(l2[43]), computed=str(check_digit(comp)), valid=fix_digits(l2[43]) == str(check_digit(comp)))
    return out


def fmt_mrz_date(s, expiry=False):
    if not s or len(s) != 6 or not s.isdigit():
        return s
    y = int(s[:2])
    year = 2000 + y if (expiry or y <= 30) else 1900 + y
    return f"{s[4:6]}/{s[2:4]}/{year}"


FIELD_LABELS = {"surname": "surname", "given names": "given_names", "name": "name", "passport no": "document_number",
                "document no": "document_number", "nationality": "nationality", "date of birth": "date_of_birth",
                "dob": "date_of_birth", "date of expiry": "expiry_date", "sex": "sex", "gender": "sex"}


def build_case(store, user, doc_rec, selfie_rec, res, quality, annotated_path):
    """Map a Screener result to the VerificationCase shape used by the front end."""
    m = res["modules"]
    ev = res["evidence"]
    mrz = ev.get("mrz")
    status = {"pass": "REVIEW READY", "review": "MANUAL REVIEW REQUIRED", "reject": "MANUAL REVIEW REQUIRED"}[res["decision"]]
    if not quality["quality_ok"] and not mrz and not m["face_match"]["doc_face_found"]:
        status = "INSUFFICIENT IMAGE QUALITY"
    category = "PASSPORT" if mrz and mrz["kind"] == "passport" else "VISA" if mrz and mrz["kind"] == "visa" else "IDENTITY DOCUMENT"

    E = []
    fc = m["forged_characters"]
    E.append(dict(source="Forged-character detector (YOLO26s)",
                  status="WARN" if fc["boxes"] else "PASS",
                  detail=f"{fc['boxes']} character region(s) above confidence {fc['threshold']:.2f}; max confidence {fc['max_conf'] or 0:.2f}."))
    pt = m["photo_tamper"]
    if pt["prob"] is None:
        E.append(dict(source="Portrait photo-swap detector", status="WARN", detail="No face found on the document; portrait checks skipped."))
    else:
        E.append(dict(source="Portrait photo-swap detector", status="FAIL" if pt["flagged"] else "PASS",
                      detail=f"P(photo swap) = {pt['prob']:.3f} (threshold {pt['threshold']:.3f}, set at 10% validation FPR)."))
        if pt.get("splice_prob") is not None:
            E.append(dict(source="Photo splice detector (ViT-B/16, CASIA 2.0)", status="WARN" if pt["splice_prob"] >= 0.4437 else "PASS",
                          detail=f"P(spliced) = {pt['splice_prob']:.3f} on the portrait crop."))
    mz = m["mrz"]
    if mz["legible"]:
        E.append(dict(source="MRZ check digits (ICAO 9303)", status="FAIL" if mz["checkdigit_fails"] else "PASS",
                      detail="All check digits valid." if not mz["checkdigit_fails"] else
                      "Failed: " + ", ".join(k for k, v in mrz["checks"].items() if not v) + "."))
        bad = mrz.get("printed_mismatches") or []
        E.append(dict(source="Printed fields vs MRZ", status="FAIL" if len(bad) >= 2 else "WARN" if bad else "PASS",
                      detail="Printed fields agree with the MRZ." if not bad else "Not matched in printed text: " + ", ".join(bad) + "."))
    else:
        E.append(dict(source="MRZ check digits (ICAO 9303)", status="WARN", detail="No machine-readable zone could be read."))
    fm = m["face_match"]
    if selfie_rec is not None:
        if fm["cosine"] is None:
            E.append(dict(source="Face match (SCRFD + ArcFace)", status="WARN",
                          detail="Face not found on " + ("the document." if not fm["doc_face_found"] else "the selfie.")))
        else:
            E.append(dict(source="Face match (SCRFD + ArcFace)", status="PASS" if fm["match"] else "FAIL",
                          detail=f"Cosine similarity {fm['cosine']:.3f} vs threshold {fm['threshold']:.3f} (0.1% FAR on LFW)."))
    tt = m["text_tamper"]
    if tt["max_prob"] is not None:
        E.append(dict(source="Text-field tamper classifier (ResNet18)", status="FAIL" if tt["flagged_fields"] else "PASS",
                      detail=f"{tt['flagged_fields']} field(s) above threshold {tt['threshold']:.3f}; max P(tampered) {tt['max_prob']:.3f}."))
    dfm = m["deepfake"]
    if dfm["prob"] is not None:
        E.append(dict(source="Selfie deepfake detector (ViT, pretrained)", status="FAIL" if dfm["flagged"] else "PASS",
                      detail=f"P(deepfake) = {dfm['prob']:.3f} (threshold {dfm['threshold']:.3f}, 1% false alarms on real faces)."))
    lv = m["liveness"]
    if lv["checked"]:
        E.append(dict(source="Liveness challenge", status="PASS" if lv["passed"] else "FAIL",
                      detail="Blink / head-turn challenge " + ("passed." if lv["passed"] else "not passed.")))
    E.append(dict(source=f"Fusion decision ({res['fusion']})",
                  status={"pass": "PASS", "review": "WARN", "reject": "FAIL"}[res["decision"]],
                  detail=f"Fraud probability {res['fraud_probability']:.3f} -> {res['decision'].upper()}."))

    fields = []
    if mrz:
        conf = float(np.mean([o["score"] for o in ev.get("ocr_items", []) if "<" in o["text"] and len(o["text"]) >= 28] or [0.9]))
        vals = dict(document_number=mrz["doc_no"], surname=mrz["surname"], given_names=mrz["given"], nationality=mrz["nat"],
                    date_of_birth=fmt_mrz_date(mrz["dob"]), sex=mrz["sex"], expiry_date=fmt_mrz_date(mrz["exp"], True))
        for k, v in vals.items():
            fields.append((k, v or None, conf))
    else:
        for o in ev.get("ocr_items", []):
            if ":" in o["text"]:
                k, v = o["text"].split(":", 1)
                key = FIELD_LABELS.get(k.strip().lower())
                if key and v.strip() and key not in [f[0] for f in fields]:
                    fields.append((key, v.strip(), o["score"]))
    extracted = [dict(id=store.new_id(), field_name=k, original_value=v, corrected_value=None, confidence=round(float(c), 4),
                      is_corrected=False) for k, v, c in fields]

    H, W = quality["metrics"]["height"], quality["metrics"]["width"]
    regions = [dict(bbox=x["box"], area_ratio=round((x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1]) / max(H * W, 1), 5),
                    region_anomaly_score=x["prob"], reason="Text-field tamper classifier") for x in ev.get("text_tamper_fields", [])]
    regions += [dict(bbox=[round(v, 1) for v in b[:4]], area_ratio=round((b[2] - b[0]) * (b[3] - b[1]) / max(H * W, 1), 5),
                    region_anomaly_score=b[4], reason="Forged-character detector (YOLO26s)") for b in ev["forged_char_boxes"]]
    if pt["flagged"] and ev.get("doc_face_box"):
        b = ev["doc_face_box"]
        regions.append(dict(bbox=b, area_ratio=round((b[2] - b[0]) * (b[3] - b[1]) / max(H * W, 1), 5),
                            region_anomaly_score=pt["prob"], reason="Portrait photo-swap detector"))
    scores = [v for v in (pt["prob"], pt.get("splice_prob"), fc["max_conf"]) if v is not None]

    preds = [dict(model_name="Forged-character detector", model_version="YOLO26s fcd-v2", prediction_label=f"{fc['boxes']} regions",
                  confidence=fc["max_conf"] or 0.0)]
    if pt["prob"] is not None:
        preds.append(dict(model_name="Portrait photo-swap detector", model_version="resnet18 stage2-v1",
                          prediction_label="SWAPPED" if pt["flagged"] else "GENUINE", confidence=pt["prob"]))
        preds.append(dict(model_name="Photo splice detector", model_version="ViT-B/16 casia2-v1",
                          prediction_label="SPLICED" if (pt.get("splice_prob") or 0) >= 0.4437 else "AUTHENTIC", confidence=pt.get("splice_prob") or 0))
    if fm["cosine"] is not None:
        preds.append(dict(model_name="Face verification", model_version="SCRFD+ArcFace buffalo_l",
                          prediction_label="MATCH" if fm["match"] else "NO MATCH", confidence=fm["cosine"]))
    preds.append(dict(model_name="Fusion", model_version=res["fusion"], prediction_label=res["decision"].upper(),
                      confidence=res["fraud_probability"]))

    now = _now()
    from datetime import datetime, timezone
    import secrets
    case = dict(
        id=store.new_id(),
        case_code=f"IDS-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{secrets.token_hex(3).upper()}",
        file_uuid=doc_rec["file_uuid"], selfie_uuid=selfie_rec["file_uuid"] if selfie_rec else None,
        original_filename=doc_rec["original_filename"], mime_type=doc_rec["mime_type"],
        document_category=category, verification_status=status,
        overall_confidence=round(1 - res["fraud_probability"], 4), processing_time_ms=round(res["total_sec"] * 1000, 1),
        review_status="DRAFT", quality=quality,
        consistency_checks=dict(decision=res["decision"], fraud_probability=res["fraud_probability"], reasons=res["reasons"],
                                contributions=res["contributions"], features=res["features"], timings_sec=res["timings_sec"]),
        evidence=E,
        limitations=("Automated screening aid, not a final decision. Forgery training data is simulated (FCD) or generated "
                     "(seamlessClone photo swaps); results must be confirmed by an officer."),
        extracted_fields=extracted,
        mrz=dict(applicable=bool(mrz) or category != "IDENTITY DOCUMENT", mrz_detected=bool(mrz),
                 format=("TD3" if mrz and mrz["length"] == 44 else "TD2" if mrz else None) if mrz else None,
                 raw_lines=[mrz["line1"], mrz["line2"]] if mrz else [],
                 parsed_fields={k: mrz[k] for k in ("doc_no", "surname", "given", "nat", "dob", "exp", "sex")} if mrz else {},
                 check_digits=mrz_check_details(mrz["line2"], mrz["length"]) if mrz else {},
                 all_check_digits_valid=bool(mrz) and mrz["fails"] == 0,
                 ocr_cross_check={k: k not in (mrz.get("printed_mismatches") or []) for k in
                                  ("date_of_birth", "expiry_date", "document_number", "surname", "sex", "nationality")} if mrz else {},
                 note="ICAO Doc 9303 check digits computed on the OCR'd MRZ; printed fields compared by fuzzy match."),
        anomaly=dict(anomaly_score=round(max(scores) if scores else 0.0, 4), confidence=round(res["fraud_probability"], 4),
                     suspicious_regions=regions, has_heatmap=bool(annotated_path), heatmap_path=annotated_path,
                     model_version="YOLO26s + portrait detector + ViT-B/16",
                     limitations="Red boxes: forged-character detections. Green: detected portrait. Blue: MRZ region."),
        ai_predictions=preds, reviews=[], created_by=user["id"], created_by_name=user["full_name"], created_at=now, updated_at=now,
    )
    return case


def case_public(c):
    out = dict(c)
    out["anomaly"] = {k: v for k, v in c["anomaly"].items() if k != "heatmap_path"}
    return out


def write_pdf_report(case, path):
    plt = _plt()
    from matplotlib.backends.backend_pdf import PdfPages
    lines = [f"IDSecure AI - Verification Report", "", f"Case: {case['case_code']}   Created: {case['created_at'][:19]}",
             f"File: {case['original_filename']}   Category: {case['document_category']}",
             f"Status: {case['verification_status']}   Review: {case['review_status']}",
             f"Combined confidence: {case['overall_confidence'] * 100:.1f}%   Processing: {case['processing_time_ms']} ms", "",
             "Evidence:"]
    lines += [f"  [{e['status']}] {e['source']}: {e['detail']}" for e in case["evidence"]]
    lines += ["", "Extracted fields:"]
    lines += [f"  {f['field_name']}: {f['corrected_value'] or f['original_value']}" + ("  (officer corrected)" if f["is_corrected"] else "")
              for f in case["extracted_fields"]]
    if case["mrz"]["raw_lines"]:
        lines += ["", "MRZ:"] + [f"  {l}" for l in case["mrz"]["raw_lines"]]
    if case["reviews"]:
        lines += ["", "Officer reviews:"] + [f"  {r['created_at'][:19]} {r['reviewer_name']}: {r['decision']} - {r['notes'] or ''}" for r in case["reviews"]]
    lines += ["", case["limitations"]]
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.06, 0.96, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=7.2, wrap=True)
        pdf.savefig(fig)
        plt.close(fig)
        if case["anomaly"].get("heatmap_path") and Path(case["anomaly"]["heatmap_path"]).exists():
            fig = plt.figure(figsize=(8.27, 6))
            ax = fig.add_axes([0.03, 0.03, 0.94, 0.9])
            ax.imshow(cv2.cvtColor(read_bgr(case["anomaly"]["heatmap_path"]), cv2.COLOR_BGR2RGB))
            ax.axis("off")
            ax.set_title("Annotated document")
            pdf.savefig(fig)
            plt.close(fig)


def model_registry():
    """Real metrics read from the models/ folders."""
    def j(p):
        return load_json(p, {})

    yolo = j(MODELS / "fcd_yolo" / "results" / "metrics.json")
    yolo_card = j(MODELS / "fcd_yolo" / "config" / "model_card.json")
    yolo_val = yolo.get("val_overall") or yolo.get("val", {})                       # fcd-v2 keys, then fcd-v1 keys
    yolo_test = yolo.get("test_overall") or yolo.get("test_usa_cross_template", {})
    yolo_n = sum(v for v in yolo_card.get("split_samples", {}).values() if isinstance(v, int))
    vit = j(MODELS / "vit_casia2" / "results" / "metrics.json")
    por = j(PATHS["portrait_dir"] / "results" / "metrics.json")
    face = j(MODELS / "face" / "metrics.json")
    fus = j(PATHS["fusion_dir"] / "results" / "metrics.json")
    rows = [
        dict(model_name="Forged-character detector (YOLO26s)", version=yolo_card.get("version", "fcd-v1"),
             dataset_version="FCD-P/D/V country split",
             metric="mAP50", val_score=yolo_val.get("mAP50", 0), test_score=yolo_test.get("mAP50", 0),
             avg_inference_ms=750, key="fcd_yolo"),
        dict(model_name="Photo splice detector (ViT-B/16)", version="casia2-v1", dataset_version="CASIA 2.0 source-image split",
             metric="AUC", val_score=vit.get("val", {}).get("auc", 0), test_score=vit.get("test_casia2_heldout", {}).get("auc", 0),
             avg_inference_ms=200, key="vit_casia2"),
    ]
    if por:
        rows.append(dict(model_name="Portrait photo-swap detector (ResNet18)", version="stage2-v1", dataset_version="LFW identity split + seamlessClone",
                         metric="AUC", val_score=por["val"]["auc"], test_score=por["test_heldout_identities"]["auc"], avg_inference_ms=15,
                         key="portrait_tamper"))
    txt = j(PATHS["text_dir"] / "results" / "metrics.json")
    if txt:
        rows.append(dict(model_name="Text-field tamper classifier (ResNet18)", version="text-v1", dataset_version="generated field crops, name-disjoint split",
                         metric="AUC", val_score=txt["val"]["auc"], test_score=txt["test"]["auc"], avg_inference_ms=60, key="text_tamper"))
    if (PATHS["deepfake_dir"] / "deepfake_vit.onnx").exists():
        rows.append(dict(model_name="Selfie deepfake detector (ViT, pretrained)", version="prithivMLmods v2", dataset_version="pretrained (Hugging Face)",
                         metric="pretrained (not re-evaluated)", val_score=None, test_score=None, avg_inference_ms=200, key="deepfake"))
    if face:
        rows.append(dict(model_name="Face verification (SCRFD + ArcFace)", version="buffalo_l", dataset_version="LFW DevTrain/DevTest pairs",
                         metric="AUC (degraded)", val_score=face.get("degraded", {}).get("auc", 0),
                         test_score=face.get("degraded", {}).get("tar_at_far_0_1pct", 0), avg_inference_ms=120, key="face"))
    if fus:
        rows.append(dict(model_name="Fusion (LightGBM, calibrated)", version="fusion-v1", dataset_version="screening composites",
                         metric="AUC", val_score=fus.get("cv_auc", 0), test_score=fus.get("test_auc", 0), avg_inference_ms=2, key="fusion"))
    rows.append(dict(model_name="OCR + MRZ rules (RapidOCR, ICAO 9303)", version="pp-ocr-onnx", dataset_version="rules (no training)",
                     metric="self-test", val_score=1.0, test_score=1.0, avg_inference_ms=1500, key="mrz"))
    for i, r in enumerate(rows):
        r.update(id=i + 1, status="ACTIVE",
                 plots=[f"/api/models/plots/{r['key']}/{p}" for p in MODEL_PLOTS.get(r["key"], [])
                        if (MODELS / r["key"] / ("results" if r["key"] != "face" else "") / p).exists()])
    datasets = [
        dict(id=1, name="FCD-P / FCD-D / FCD-V", version="kaggle", total_images=yolo_n or 22385,
             splits_summary="train CA/IE/KR/PK, val AU/JP, test USA" + (" (640px tiles)" if yolo_n else "")),
        dict(id=2, name="CASIA 2.0", version="kaggle", total_images=12614, splits_summary="train 10878 / val 873 / test 863"),
        dict(id=3, name="LFW", version="figshare", total_images=13233, splits_summary="DevTrain 2200 pairs / DevTest 1000 pairs"),
    ]
    if por:
        datasets.append(dict(id=4, name="LFW portraits (photo-swap)", version="v1", total_images=sum(load_json(PATHS["portrait_dir"] / "config" / "model_card.json", {}).get("split_strategy", {}).get(k, 0) for k in ("train", "val", "test")),
                             splits_summary="identity-disjoint train / val / test"))
    if fus:
        datasets.append(dict(id=5, name="Screening composites (fusion)", version="v1", total_images=fus.get("n_train", 0) + fus.get("n_test", 0),
                             splits_summary=f"train {fus.get('n_train', 0)} (val identities) / test {fus.get('n_test', 0)} (test identities)"))
    return rows, datasets


def add_frontend_routes(app, get_screener):
    from fastapi import Depends, File, Header, HTTPException, Query, UploadFile
    from fastapi.responses import FileResponse
    from pydantic import BaseModel
    import uuid
    store = AppStore()

    class LoginReq(BaseModel):
        email: str
        password: str

    class ProcessReq(BaseModel):
        file_uuid: str
        apply_perspective: bool = False
        selfie_uuid: str | None = None
        liveness_pass: float | None = None

    class ReviewReq(BaseModel):
        decision: str
        notes: str = ""
        field_corrections: dict = {}

    class SubmitReq(BaseModel):
        recommendation: str = ""
        notes: str = ""
        field_corrections: dict = {}

    class CreateUserReq(BaseModel):
        email: str
        full_name: str
        password: str
        role: str

    class UpdateUserReq(BaseModel):
        full_name: str | None = None
        role: str | None = None
        is_active: bool | None = None

    class RetentionReq(BaseModel):
        retention_days: int

    def current_user(authorization: str | None = Header(None)):
        tok = (authorization or "").removeprefix("Bearer ").strip()
        uid = store.d["sessions"].get(tok)
        u = next((x for x in store.d["users"] if x["id"] == uid), None)
        if not u or not u["is_active"]:
            raise HTTPException(401, "Not authenticated.")
        return u

    def admin(u=Depends(current_user)):
        if u["role"] != "Administrator":
            raise HTTPException(403, "Administrator role required.")
        return u

    # Workflow: officer screens (DRAFT) -> submits (AWAITING_REVIEW) -> reviewer APPROVED / REJECTED / RETURNED;
    # a RETURNED case goes back to its officer, who fixes it and resubmits. Administrators can act in either role.
    def officer(u=Depends(current_user)):
        if u["role"] not in ("Verification Officer", "Administrator"):
            raise HTTPException(403, "Only verification officers can screen and submit cases.")
        return u

    def reviewer(u=Depends(current_user)):
        if u["role"] not in ("Reviewer", "Administrator"):
            raise HTTPException(403, "Only reviewers can decide cases.")
        return u

    def visible_cases(u):
        cs = store.d["cases"]
        return [c for c in cs if c.get("created_by") == u["id"]] if u["role"] == "Verification Officer" else cs

    def apply_corrections(c, corrections):
        for f in c["extracted_fields"]:
            if f["field_name"] in corrections and corrections[f["field_name"]]:
                f["corrected_value"] = corrections[f["field_name"]]
                f["is_corrected"] = True

    def add_event(c, u, action, notes, corrections=None, recommendation=None):
        c["reviews"].insert(0, dict(id=store.new_id(), action=action, decision=action, notes=notes, reviewer_name=u["full_name"],
                                    actor_role=u["role"], recommendation=recommendation or None, corrections=corrections or {},
                                    created_at=_now()))
        c["updated_at"] = c["reviews"][0]["created_at"]

    @app.post("/api/auth/login")
    def login(req: LoginReq):
        u = next((x for x in store.d["users"] if x["email"] == req.email.strip().lower()), None)
        if not u or not _check_pw(req.password, u["password_hash"]):
            store.audit(None, "LOGIN_FAILED", "AUTH", None, req.email)
            raise HTTPException(401, "Invalid email or password.")
        if not u["is_active"]:
            raise HTTPException(403, "Account is disabled. Contact Administrator.")
        import secrets
        tok = secrets.token_urlsafe(32)
        with store.lock:
            store.d["sessions"][tok] = u["id"]
        store.audit(u, "LOGIN_SUCCESS", "AUTH", str(u["id"]), f"role={u['role']}")
        return dict(access_token=tok, token_type="bearer", user=store.public(u))

    @app.post("/api/auth/logout")
    def logout(u=Depends(current_user), authorization: str | None = Header(None)):
        with store.lock:
            store.d["sessions"].pop((authorization or "").removeprefix("Bearer ").strip(), None)
        store.audit(u, "LOGOUT", "AUTH", str(u["id"]))
        return dict(message="Logged out successfully.")

    @app.get("/api/auth/me")
    def me(u=Depends(current_user)):
        return store.public(u)

    @app.post("/api/verification/upload")
    def upload(file: UploadFile = File(...), u=Depends(current_user)):
        data = file.file.read()
        if not data:
            raise HTTPException(400, "Uploaded file is empty.")
        if len(data) > 10 * 1024 * 1024:
            raise HTTPException(400, "File exceeds maximum allowed size (10 MB).")
        sig = {b"\xff\xd8\xff": (".jpg", "image/jpeg"), b"\x89PNG": (".png", "image/png"), b"%PDF": (".pdf", "application/pdf")}
        ext, mime = next((v for k, v in sig.items() if data.startswith(k)), (None, None))
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            ext, mime = ".webp", "image/webp"
        if not ext:
            raise HTTPException(400, "Unsupported file type. Upload JPG, PNG, WEBP or PDF.")
        fid = str(uuid.uuid4())
        dest = STORE_DIR / "uploads" / f"{fid}{ext}"
        dest.write_bytes(data)
        rec = dict(file_uuid=fid, original_filename=file.filename or dest.name, mime_type=mime, file_size_bytes=len(data),
                   sha256=hashlib.sha256(data).hexdigest(), storage_path=str(dest), uploaded_by=u["id"], created_at=_now())
        with store.lock:
            store.d["documents"][fid] = rec
            store.save()
        store.audit(u, "DOCUMENT_UPLOADED", "DOCUMENT", fid, f"size={len(data)}")
        return {k: rec[k] for k in ("file_uuid", "original_filename", "mime_type", "file_size_bytes")}

    def load_image(rec):
        if rec["mime_type"] == "application/pdf":
            raise HTTPException(400, "PDF screening needs an image: export the page as JPG or PNG.")
        img = read_bgr(rec["storage_path"])
        if img is None:
            raise HTTPException(400, "Could not decode the image.")
        return img

    @app.post("/api/verification/process")
    def process(req: ProcessReq, u=Depends(officer)):
        doc_rec = store.d["documents"].get(req.file_uuid)
        if not doc_rec:
            raise HTTPException(404, "Uploaded document not found.")
        selfie_rec = store.d["documents"].get(req.selfie_uuid) if req.selfie_uuid else None
        doc = load_image(doc_rec)
        selfie = load_image(selfie_rec) if selfie_rec else None
        s = get_screener()
        res = s.screen(doc, selfie, req.liveness_pass, annotate=True)
        ann = STORE_DIR / "annotated" / f"{req.file_uuid}.jpg"
        ann.write_bytes(base64.b64decode(res.pop("annotated_document").split(",", 1)[1]))
        case = build_case(store, u, doc_rec, selfie_rec, res, quality_metrics(limit_size(doc)), str(ann))
        with store.lock:
            store.d["cases"].insert(0, case)
            store.save()
        store.audit(u, "CASE_PROCESSED", "VERIFICATION_CASE", case["case_code"], f"decision={res['decision']}")
        return case_public(case)

    @app.get("/api/verification/history")
    def history(search: str | None = None, category: str | None = None, status: str | None = Query(None),
                review: str | None = None, page: int = 1, page_size: int = 15, u=Depends(current_user)):
        items = visible_cases(u)
        if review and review != "ALL":
            want = set(review.split(","))
            items = [c for c in items if c["review_status"] in want]
        if search:
            s_ = search.lower()
            items = [c for c in items if s_ in c["case_code"].lower() or s_ in c["original_filename"].lower()]
        if category and category != "ALL":
            items = [c for c in items if c["document_category"] == category]
        if status and status != "ALL":
            items = [c for c in items if c["verification_status"] == status]
        page = max(page, 1)
        sl = items[(page - 1) * page_size: page * page_size]
        keys = ("id", "case_code", "document_category", "verification_status", "overall_confidence", "processing_time_ms",
                "review_status", "created_at", "updated_at", "original_filename", "created_by_name")
        return dict(total=len(items), page=page, page_size=page_size, items=[{k: c.get(k) for k in keys} for c in sl])

    def get_case_or_404(case_id, u):
        c = store.case(case_id)
        if not c:
            raise HTTPException(404, "Verification case not found.")
        if u["role"] == "Verification Officer" and c.get("created_by") != u["id"]:
            raise HTTPException(403, "This case belongs to another officer.")
        return c

    @app.get("/api/verification/{case_id}")
    def get_case(case_id: str, u=Depends(current_user)):
        return case_public(get_case_or_404(case_id, u))

    @app.post("/api/verification/{case_id}/submit")
    def submit(case_id: str, req: SubmitReq, u=Depends(officer)):
        c = get_case_or_404(case_id, u)
        if c["review_status"] not in ("DRAFT", "RETURNED"):
            raise HTTPException(409, f"Case is already {c['review_status'].replace('_', ' ').lower()}.")
        if req.recommendation not in ("", "APPROVE", "REJECT", "UNSURE"):
            raise HTTPException(400, "Recommendation must be APPROVE, REJECT or UNSURE.")
        action = "RESUBMITTED" if c["review_status"] == "RETURNED" else "SUBMITTED"
        with store.lock:
            apply_corrections(c, req.field_corrections)
            add_event(c, u, action, req.notes, req.field_corrections, req.recommendation)
            c["review_status"] = "AWAITING_REVIEW"
            store.save()
        store.audit(u, f"CASE_{action}", "VERIFICATION_CASE", c["case_code"], f"recommendation={req.recommendation or 'none'}")
        return case_public(c)

    @app.post("/api/verification/{case_id}/review")
    def review(case_id: str, req: ReviewReq, u=Depends(reviewer)):
        c = get_case_or_404(case_id, u)
        if req.decision not in ("APPROVED", "REJECTED", "RETURNED"):
            raise HTTPException(400, "Decision must be APPROVED, REJECTED or RETURNED.")
        if c["review_status"] != "AWAITING_REVIEW":
            raise HTTPException(409, "Only cases awaiting review can be decided.")
        if req.decision == "RETURNED" and not req.notes.strip():
            raise HTTPException(400, "Tell the officer what to fix when returning a case.")
        with store.lock:
            apply_corrections(c, req.field_corrections)
            add_event(c, u, req.decision, req.notes, req.field_corrections)
            c["review_status"] = req.decision
            store.save()
        store.audit(u, f"CASE_{req.decision}", "VERIFICATION_CASE", c["case_code"], f"by={u['role']}")
        return case_public(c)

    @app.get("/api/verification/{case_id}/heatmap")
    def heatmap(case_id: str, u=Depends(current_user)):
        p = get_case_or_404(case_id, u)["anomaly"].get("heatmap_path")
        if not p or not Path(p).exists():
            raise HTTPException(404, "Heatmap not available for this case.")
        return FileResponse(p, media_type="image/jpeg")

    @app.get("/api/verification/{case_id}/document")
    def document_file(case_id: str, u=Depends(current_user)):
        rec = store.d["documents"].get(get_case_or_404(case_id, u)["file_uuid"])
        if not rec or not Path(rec["storage_path"]).exists():
            raise HTTPException(404, "Stored document not found.")
        return FileResponse(rec["storage_path"], media_type=rec["mime_type"])

    @app.get("/api/reports/{case_id}/pdf")
    def pdf(case_id: str, u=Depends(current_user)):
        c = get_case_or_404(case_id, u)
        path = STORE_DIR / "reports" / f"{c['case_code']}_report.pdf"
        write_pdf_report(c, path)
        store.audit(u, "PDF_REPORT_DOWNLOADED", "REPORT", c["case_code"])
        return FileResponse(path, media_type="application/pdf", filename=f"{c['case_code']}_IDSecure_Report.pdf")

    def summary(cs=None):
        cs = store.d["cases"] if cs is None else cs
        from collections import Counter
        daily = Counter(c["created_at"][:10] for c in cs)
        keys = ("case_code", "document_category", "verification_status", "review_status", "overall_confidence",
                "processing_time_ms", "created_at", "original_filename", "created_by_name")
        return dict(
            total_processed=len(cs), awaiting_review=sum(c["review_status"] == "AWAITING_REVIEW" for c in cs),
            completed_screenings=sum(c["review_status"] in ("APPROVED", "REJECTED") for c in cs),
            review_distribution=[dict(name=k, value=v) for k, v in Counter(c["review_status"] for c in cs).items()],
            processing_errors=sum(c["verification_status"] == "PROCESSING ERROR" for c in cs),
            avg_processing_time_ms=round(float(np.mean([c["processing_time_ms"] for c in cs])) if cs else 0.0, 2),
            category_distribution=[dict(name=k, value=v) for k, v in Counter(c["document_category"] for c in cs).items()],
            status_distribution=[dict(name=k, value=v) for k, v in Counter(c["verification_status"] for c in cs).items()],
            daily_activity=[dict(date=d, count=daily[d]) for d in sorted(daily)[-14:]],
            recent_cases=[{k: c.get(k) for k in keys} for c in cs[:8]],
        )

    def _hours(a, b):
        from datetime import datetime
        return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() / 3600

    def case_brief(c, **extra):
        cc = c["consistency_checks"]
        return dict(case_code=c["case_code"], document_category=c["document_category"], review_status=c["review_status"],
                    verification_status=c["verification_status"], decision=cc.get("decision"),
                    fraud_probability=cc.get("fraud_probability"), created_by_name=c.get("created_by_name"),
                    created_at=c["created_at"], updated_at=c.get("updated_at"), **extra)

    def officer_view(u, cs):
        from collections import Counter
        st = Counter(c["review_status"] for c in cs)
        todo = [case_brief(c, last_note=next((r["notes"] for r in c["reviews"] if r["action"] == "RETURNED"), None))
                for c in cs if c["review_status"] in ("RETURNED", "DRAFT")]
        todo.sort(key=lambda x: (x["review_status"] != "RETURNED", x["created_at"]), reverse=False)
        updates = sorted(({**case_brief(c), **{k: r[k] for k in ("action", "notes", "reviewer_name", "actor_role")},
                           "at": r["created_at"]} for c in cs for r in c["reviews"] if r.get("actor_role") != "Verification Officer"
                          and r["action"] in ("APPROVED", "REJECTED", "RETURNED")), key=lambda x: x["at"], reverse=True)[:8]
        decided = st["APPROVED"] + st["REJECTED"]
        return dict(kind="officer", counts=dict(draft=st["DRAFT"], awaiting=st["AWAITING_REVIEW"], returned=st["RETURNED"],
                                                 approved=st["APPROVED"], rejected=st["REJECTED"]),
                    approval_rate=round(st["APPROVED"] / decided, 3) if decided else None,
                    action_items=todo[:8], updates=updates)

    def reviewer_view(u, cs):
        from collections import Counter
        now = _now()
        queue = [case_brief(c, waiting_hours=round(_hours(next((r["created_at"] for r in c["reviews"]
                                                                  if r["action"] in ("SUBMITTED", "RESUBMITTED")), c["created_at"]), now), 1),
                            recommendation=next((r.get("recommendation") for r in c["reviews"]
                                                 if r["action"] in ("SUBMITTED", "RESUBMITTED")), None),
                            officer_notes=next((r["notes"] for r in c["reviews"] if r["action"] in ("SUBMITTED", "RESUBMITTED")), None))
                 for c in cs if c["review_status"] == "AWAITING_REVIEW"]
        queue.sort(key=lambda x: -(x["fraud_probability"] or 0))
        mine, turn = [], []
        for c in cs:
            evs = c["reviews"][::-1]  # oldest first
            for i, r in enumerate(evs):
                if r["action"] in ("APPROVED", "REJECTED", "RETURNED") and r["reviewer_name"] == u["full_name"]:
                    mine.append({**case_brief(c), "action": r["action"], "notes": r["notes"], "at": r["created_at"]})
                    sub = next((p["created_at"] for p in evs[:i][::-1] if p["action"] in ("SUBMITTED", "RESUBMITTED")), None)
                    if sub:
                        turn.append(_hours(sub, r["created_at"]))
        mine.sort(key=lambda x: x["at"], reverse=True)
        mix = Counter(m["action"] for m in mine)
        # Where the reviewer disagreed with the AI's recommendation.
        overrides = sum((m["action"] == "APPROVED" and m["decision"] == "reject") or (m["action"] == "REJECTED" and m["decision"] == "pass")
                        for m in mine)
        return dict(kind="reviewer", queue=queue[:10], queue_size=len(queue),
                    high_risk=sum((q["fraud_probability"] or 0) >= 0.5 for q in queue),
                    oldest_hours=max((q["waiting_hours"] for q in queue), default=0),
                    decided_today=sum(m["at"][:10] == now[:10] for m in mine),
                    decision_mix=[dict(name=k, value=mix[k]) for k in ("APPROVED", "REJECTED", "RETURNED")],
                    avg_turnaround_hours=round(float(np.mean(turn)), 1) if turn else None,
                    ai_overrides=overrides, recent_decisions=mine[:6])

    def admin_view(u, cs):
        from collections import Counter
        users = store.d["users"]
        roles = Counter(x["role"] for x in users if x["is_active"])
        st = Counter(c["review_status"] for c in cs)
        per = {}
        for c in cs:
            p = per.setdefault(c.get("created_by_name") or "Unknown", dict(name=c.get("created_by_name") or "Unknown",
                                                                          screened=0, approved=0, rejected=0, returned=0))
            p["screened"] += 1
            p["returned"] += sum(r["action"] == "RETURNED" for r in c["reviews"])
            if c["review_status"] in ("APPROVED", "REJECTED"):
                p[c["review_status"].lower()] += 1
        today = _now()[:10]
        audit = store.d["audit"]
        return dict(kind="admin",
                    users=dict(total=len(users), active=sum(x["is_active"] for x in users),
                               by_role=[dict(name=r, value=roles[r]) for r in ROLES]),
                    pipeline=[dict(name=k, value=st[k]) for k in ("DRAFT", "AWAITING_REVIEW", "RETURNED", "APPROVED", "REJECTED")],
                    officers=sorted(per.values(), key=lambda p: -p["screened"]),
                    logins_today=sum(a["action"] == "LOGIN_SUCCESS" and a["created_at"][:10] == today for a in audit),
                    failed_logins_today=sum(a["action"] == "LOGIN_FAILED" and a["created_at"][:10] == today for a in audit),
                    events_today=sum(a["created_at"][:10] == today for a in audit),
                    recent_audit=audit[:8], retention_days=store.d["settings"]["retention_days"])

    @app.get("/api/dashboard/summary")
    def dashboard(u=Depends(current_user)):
        cs = visible_cases(u)
        view = {"Verification Officer": officer_view, "Reviewer": reviewer_view, "Administrator": admin_view}[u["role"]](u, cs)
        return dict(summary(cs), role_view=view)

    def evaluation():
        rows, _ = model_registry()
        return dict(bars=[dict(metric=r["model_name"].split(" (")[0], metric_name=r["metric"], val=round(r["val_score"] * 100, 1),
                               test=round(r["test_score"] * 100, 1)) for r in rows if r["key"] != "mrz" and r["val_score"] is not None],
                    test_samples=sum(d["total_images"] for d in model_registry()[1]),
                    ocr=dict(backend="RapidOCR (PP-OCR ONNX)"),
                    notes="Held-out test scores from each model's own test split: FCD USA template (mAP50), CASIA 2.0 test "
                          "(AUC), LFW test identities (portrait AUC), LFW DevTest pairs (face TAR at 0.1% FAR), fusion test "
                          "composites (AUC).")

    @app.get("/api/dashboard/analytics")
    def analytics(u=Depends(current_user)):
        return dict(live_volume=summary(visible_cases(u)), held_out_evaluation=evaluation())

    @app.get("/api/models")
    def models(u=Depends(current_user)):
        rows, datasets = model_registry()
        return dict(models=rows, datasets=datasets)

    @app.get("/api/models/metrics")
    def models_metrics(u=Depends(current_user)):
        return evaluation()

    @app.get("/api/models/plots/{key}/{name}")
    def model_plot(key: str, name: str):
        if key not in MODEL_PLOTS or name not in MODEL_PLOTS[key]:
            raise HTTPException(404, "plot not found")
        p = MODELS / key / ("results" if key != "face" else "") / name
        if not p.exists():
            raise HTTPException(404, "plot not generated yet")
        return FileResponse(p, media_type="image/png")

    @app.get("/api/admin/users")
    def users(u=Depends(admin)):
        return dict(users=[store.public(x) for x in store.d["users"]])

    @app.post("/api/admin/users")
    def create_user(req: CreateUserReq, u=Depends(admin)):
        if req.role not in ROLES:
            raise HTTPException(400, f"Unknown role '{req.role}'.")
        if any(x["email"] == req.email.strip().lower() for x in store.d["users"]):
            raise HTTPException(400, "Email already registered.")
        with store.lock:
            nu = store.add_user(req.email, req.full_name, req.password, req.role)
            store.save()
        store.audit(u, "USER_CREATED", "USER", str(nu["id"]), f"role={req.role}")
        return store.public(nu)

    @app.put("/api/admin/users/{user_id}")
    def update_user(user_id: int, req: UpdateUserReq, u=Depends(admin)):
        x = next((x for x in store.d["users"] if x["id"] == user_id), None)
        if not x:
            raise HTTPException(404, "User not found.")
        if req.role is not None and req.role not in ROLES:
            raise HTTPException(400, f"Unknown role '{req.role}'.")
        with store.lock:
            for k in ("full_name", "role", "is_active"):
                if getattr(req, k) is not None:
                    x[k] = getattr(req, k)
            store.save()
        store.audit(u, "USER_UPDATED", "USER", str(user_id))
        return dict(status="updated", user_id=user_id)

    @app.get("/api/admin/audit-logs")
    def audit_logs(limit: int = 100, u=Depends(admin)):
        return dict(logs=store.d["audit"][:limit], retention_days=store.d["settings"]["retention_days"])

    @app.put("/api/admin/settings")
    def settings(req: RetentionReq, u=Depends(admin)):
        with store.lock:
            store.d["settings"]["retention_days"] = req.retention_days
            store.save()
        store.audit(u, "SETTINGS_UPDATED", "SYSTEM_SETTING", "retention_days", f"days={req.retention_days}")
        return dict(retention_days=req.retention_days)

    return store


# ============================================================================
# 10. CLI
# ============================================================================
def cmd_selftest(_):
    print("MRZ rules self-test:", selftest_mrz())
    s = Screener()
    print("loaded in", s.load_seconds, "s")
    print(json.dumps(s.info(), indent=2))
    blank = np.full((700, 1000, 3), 200, np.uint8)
    out = s.screen(blank, blank.copy(), None, annotate=False)
    print("blank document ->", out["decision"], out["fraud_probability"], out["timings_sec"], "total", out["total_sec"], "s")
    print("selftest OK")


def cmd_screen(a):
    s = Screener()
    doc = read_bgr(a.document)
    selfie = read_bgr(a.selfie) if a.selfie else None
    out = s.screen(doc, selfie, a.liveness, annotate=bool(a.out))
    if a.out:
        data = base64.b64decode(out.pop("annotated_document").split(",", 1)[1])
        Path(a.out).write_bytes(data)
    out["evidence"].pop("ocr_text", None)
    out["evidence"].pop("ocr_items", None)
    print(json.dumps(out, indent=2))


def cmd_serve(a):
    import uvicorn
    uvicorn.run(create_app(), host=a.host, port=a.port)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest").set_defaults(fn=cmd_selftest)
    c = sub.add_parser("calibrate-face")
    c.add_argument("--lfw", default=str(PATHS["lfw_dir"]))
    c.add_argument("--max-dev-pairs", type=int, default=None)
    c.add_argument("--max-test-pairs", type=int, default=None)
    c.set_defaults(fn=lambda a: calibrate_face(Path(a.lfw), max_dev_pairs=a.max_dev_pairs, max_test_pairs=a.max_test_pairs))
    s = sub.add_parser("screen")
    s.add_argument("document")
    s.add_argument("selfie", nargs="?")
    s.add_argument("--liveness", type=float, default=None)
    s.add_argument("--out", help="write the annotated document here")
    s.set_defaults(fn=cmd_screen)
    tp = sub.add_parser("train-portrait")
    tp.add_argument("--model", default="resnet18")
    tp.add_argument("--epochs", type=int, default=20)
    tp.add_argument("--img-size", type=int, default=160)
    tp.add_argument("--lr", type=float, default=3e-4)
    tp.add_argument("--no-overfit-check", action="store_true")
    tp.set_defaults(fn=lambda a: train_portrait(PATHS["lfw_dir"], a.model, a.epochs, lr=a.lr, img_size=a.img_size,
                                               overfit_check=not a.no_overfit_check))
    tt = sub.add_parser("train-text")
    tt.add_argument("--epochs", type=int, default=8)
    tt.set_defaults(fn=lambda a: train_text(epochs=a.epochs))
    tf = sub.add_parser("train-fusion")
    tf.add_argument("--n-train", type=int, default=600)
    tf.add_argument("--n-test", type=int, default=300)
    tf.set_defaults(fn=lambda a: train_fusion(a.n_train, a.n_test))
    v = sub.add_parser("serve")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)
    v.set_defaults(fn=cmd_serve)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
