# Code cells extracted verbatim from reference/nextgen_id_screening_colab.ipynb (Colab/Kaggle GPU notebook).
# Training code for M1 (YOLO26) and M2 stage 1 (ViT on CASIA) is here; those models were trained on Kaggle.
# This file is for reference and the report. The CPU runtime is ../nextgen.py.

# ===================== CELL 3 =====================
# Colab setup: run once, then restart the runtime if Colab asks you to.
# CPU ONNX Runtime is the most compatible default across Colab GPU images.
%pip install -q -U ultralytics timm onnx onnxruntime kagglehub lightgbm rapidfuzz scikit-learn pyyaml tqdm matplotlib joblib
%pip install -q insightface
%pip install -q --no-deps rapidocr_onnxruntime
%pip install -q pyclipper shapely six

# ===================== CELL 5 =====================
import os
import sys
import json
import math
import re
import random
import shutil
import time
import hashlib
import collections
import itertools
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from PIL import Image

warnings.filterwarnings("ignore")

ON_KAGGLE = Path("/kaggle/working").exists()
WORK = Path("/kaggle/working") if ON_KAGGLE else Path("/content/work")
ART = WORK / "artifacts"
for d in (WORK, ART):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
FAST = True

P = dict(
    yolo_imgsz=1024,
    yolo_epochs=12 if FAST else 80,
    yolo_batch=8,
    yolo_fraction=0.3 if FAST else 1.0,
    yolo_patience=15,
    yolo_close_mosaic=3 if FAST else 10,
    run_overfit=not FAST,
    casia_epochs=3 if FAST else 10,
    casia_cap=(3000, 600, 600) if FAST else None,
    portrait_docs=(600, 150, 150) if FAST else (3000, 800, 800),
    portrait_epochs=3 if FAST else 12,
    text_docs=(250, 80, 80) if FAST else (1500, 400, 400),
    text_epochs=3 if FAST else 15,
    fusion_docs=(300, 150) if FAST else (1200, 500),
    lfw_extra_impostors=100000,
    workers=2,
)

EXISTING_M1 = ""
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MEAN_HALF = np.array([0.5, 0.5, 0.5], np.float32)
STD_HALF = np.array([0.5, 0.5, 0.5], np.float32)
MEAN_IMNET = np.array([0.485, 0.456, 0.406], np.float32)
STD_IMNET = np.array([0.229, 0.224, 0.225], np.float32)

def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

def read_bgr(path):
    return cv2.imread(str(path), cv2.IMREAD_COLOR)

def jpeg(img, quality):
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img

def to_tensor(rgb, mean, std):
    x = (rgb.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))

def pick(rng, seq):
    return seq[int(rng.integers(len(seq)))]

seed_all(SEED)
print("device:", DEVICE, "| work dir:", WORK, "| FAST:", FAST)
if DEVICE == "cuda":
    print(torch.cuda.get_device_name(0))

# ===================== CELL 7 =====================
import kagglehub
import os
import shutil
from pathlib import Path

if not Path("/kaggle/working").exists():
    kaggle_config = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_config.exists():
        from google.colab import files
        print("Upload kaggle.json from Kaggle -> Settings -> API -> Create New Token")
        uploaded = files.upload()
        if "kaggle.json" not in uploaded:
            raise RuntimeError("kaggle.json was not uploaded. Download it from Kaggle Settings -> API and upload it here.")
        kaggle_config.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy("kaggle.json", kaggle_config)
        kaggle_config.chmod(0o600)

SLUGS = {
    "fcd_p": "turabbajeer/forged-characters-detection-on-passports",
    "fcd_d": "turabbajeer/forged-characters-detection-on-driving-licence",
    "fcd_v": "turabbajeer/forged-character-detection-dataset-on-visa-cards",
    "casia": "divg07/casia-20-image-tampering-detection-dataset",
    "lfw": "jessicali9530/lfw-dataset",
    "celeba": "jessicali9530/celeba-dataset",
}

def fetch(slug):
    owner, name = slug.split("/")
    for candidate in (
        Path("/kaggle/input") / name,
        Path("/kaggle/input/datasets") / owner / name,
    ):
        if candidate.exists():
            return candidate
    return Path(kagglehub.dataset_download(slug))

DATA = {key: fetch(slug) for key, slug in SLUGS.items()}
for key, path in DATA.items():
    print(f"{key:7s} {path}")

# ===================== CELL 9 =====================
def ext_counts(root):
    counts = collections.Counter(p.suffix.lower() for p in Path(root).rglob("*") if p.is_file())
    return dict(counts.most_common(8))

def peek(root):
    for ext in (".txt", ".xml", ".json", ".csv"):
        files = sorted(Path(root).rglob("*" + ext))
        if files:
            print("  first", ext, files[0].relative_to(root), "of", len(files))
            print("   ", files[0].read_text(errors="ignore")[:300].replace("\n", " | "))

for key in ("fcd_p", "fcd_d", "fcd_v"):
    print(key, ext_counts(DATA[key]))
    print("  top level:", sorted(x.name for x in Path(DATA[key]).iterdir())[:8])
    peek(DATA[key])

# ===================== CELL 11 =====================
import xml.etree.ElementTree as ET
from collections import defaultdict

BOX_FOLDERS = {
    "images", "image", "imgs",
    "labels", "label", "annotations", "annotation",
    "json", "jsons", "json files", "json_files", "boxes", "box",
    "xml", "txt", "jpegimages", "yolo", "voc",
}

DOC_SETS = (
    ("fcd_p", "passport"),
    ("fcd_d", "licence"),
    ("fcd_v", "visa"),
)

PLAN = {
    "canada": "train",
    "ireland": "train",
    "korea": "train",
    "pakistan": "train",
    "australia": "val",
    "japan": "val",
    "usa": "test",
}

COUNTRY_TOKENS = {
    "canada": {"canada", "canadian", "can", "ca"},
    "ireland": {"ireland", "irish", "irl", "ie"},
    "korea": {"korea", "korean", "kor", "kr", "southkorea"},
    "pakistan": {"pakistan", "pakistani", "pak", "pk"},
    "australia": {"australia", "australian", "aus", "au"},
    "japan": {"japan", "japanese", "jpn", "jp"},
    "usa": {"usa", "us", "america", "american", "unitedstates", "states"},
}

def clean_part(s: str) -> str:
    return " ".join(s.lower().replace("_", " ").replace("-", " ").split())

def norm_key(rel_parent, stem) -> str:
    parts = [
        clean_part(x)
        for x in Path(rel_parent).parts
        if clean_part(x) and clean_part(x) not in BOX_FOLDERS
    ]
    clean_stem = clean_part(str(stem))
    return "/".join(parts + [clean_stem])

def extract_abs_boxes(obj) -> list:
    boxes = []
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, (list, tuple)) and len(item) >= 4:
                try:
                    x1, y1, x2, y2 = map(float, item[:4])
                    boxes.append(("abs", x1, y1, x2, y2))
                except (TypeError, ValueError):
                    pass
            elif isinstance(item, dict):
                boxes.extend(extract_abs_boxes(item))
    elif isinstance(obj, dict):
        if "bbox" in obj and isinstance(obj["bbox"], list):
            boxes.extend(extract_abs_boxes(obj["bbox"]))
        for k in ("boxes", "bboxes", "annotations", "detections"):
            if k in obj:
                boxes.extend(extract_abs_boxes(obj[k]))
    return boxes

def read_yolo_txt(p: Path):
    boxes = []
    for line in p.read_text(errors="ignore").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            return None
        if len(vals) == 5:
            boxes.append(("norm", vals[1], vals[2], vals[3], vals[4]))
        elif len(vals) > 5 and len(vals) % 2 == 1:
            xs, ys = vals[1::2], vals[2::2]
            boxes.append((
                "norm",
                (min(xs) + max(xs)) / 2,
                (min(ys) + max(ys)) / 2,
                max(xs) - min(xs),
                max(ys) - min(ys),
            ))
        else:
            return None
    return boxes

def read_voc_xml(p: Path):
    try:
        root = ET.parse(p).getroot()
    except ET.ParseError:
        return None
    if root.tag != "annotation":
        return None
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        try:
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (TypeError, ValueError):
            continue
        boxes.append(("abs", x1, y1, x2, y2))
    return boxes

def read_json_ann(p: Path, root: Path):
    try:
        d = json.loads(p.read_text(errors="ignore"))
    except Exception:
        return None

    if isinstance(d, dict) and "images" in d and "annotations" in d:
        files = {im["id"]: Path(im["file_name"]) for im in d["images"]}
        out = {}
        for f in files.values():
            out.setdefault(norm_key(f.parent, f.stem), [])
        for a in d["annotations"]:
            f = files.get(a["image_id"])
            if f is None:
                continue
            x, y, w, h = a["bbox"]
            out[norm_key(f.parent, f.stem)].append(("abs", x, y, x + w, y + h))
        return out

    boxes = extract_abs_boxes(d)
    rel_parent = p.relative_to(root).parent
    stem = p.stem

    if isinstance(d, dict) and isinstance(d.get("path"), str) and d["path"].strip():
        ep = Path(d["path"].strip())
        if ep.parent != Path("."):
            rel_parent = ep.parent
        if ep.stem:
            stem = ep.stem

    return {norm_key(rel_parent, stem): boxes}

def read_csv_boxes(p: Path):
    try:
        table = pd.read_csv(p)
    except Exception:
        return None
    cols = {c.lower(): c for c in table.columns}
    name_col = next(
        (cols[k] for k in ("filename", "file_name", "image", "image_id", "path") if k in cols),
        None,
    )
    if name_col is None or not all(k in cols for k in ("xmin", "ymin", "xmax", "ymax")):
        return None
    out = {}
    for r in table.to_dict("records"):
        f = Path(str(r[name_col]))
        out.setdefault(norm_key(f.parent, f.stem), []).append((
            "abs",
            float(r[cols["xmin"]]),
            float(r[cols["ymin"]]),
            float(r[cols["xmax"]]),
            float(r[cols["ymax"]]),
        ))
    return out

def collect_annotations(root: Path):
    by_key = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        key = norm_key(p.relative_to(root).parent, p.stem)
        if ext == ".txt":
            b = read_yolo_txt(p)
            if b is not None:
                by_key[key] = b
        elif ext == ".xml":
            b = read_voc_xml(p)
            if b is not None:
                by_key[key] = b
        elif ext == ".json":
            d = read_json_ann(p, root)
            if d:
                for k, v in d.items():
                    if k in by_key:
                        by_key[k].extend(v)
                    else:
                        by_key[k] = list(v)
        elif ext == ".csv":
            d = read_csv_boxes(p)
            if d:
                for k, v in d.items():
                    by_key.setdefault(k, []).extend(v)
    return by_key

def lookup(by_key, stem_index, key):
    if key in by_key:
        return by_key[key]
    cands = stem_index.get(key.split("/")[-1], [])
    return by_key[cands[0]] if len(cands) == 1 else None

def infer_country(rel):
    tokens = set(re.split(r"[^a-z0-9]+", str(rel).lower()))
    for country, names in COUNTRY_TOKENS.items():
        if tokens & names:
            return country
    return None

def split_for(country, group):
    if country in PLAN:
        return PLAN[country]
    h = int(hashlib.md5(group.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"

def yolo_box(b, W, H):
    kind, a, c, d, e = b
    if kind == "norm":
        xc, yc, w, h = a, c, d, e
    else:
        xc, yc, w, h = (a + d) / 2 / W, (c + e) / 2 / H, (d - a) / W, (e - c) / H
    x1, y1 = max(xc - w / 2, 0.0), max(yc - h / 2, 0.0)
    x2, y2 = min(xc + w / 2, 1.0), min(yc + h / 2, 1.0)
    if x2 - x1 <= 1e-4 or y2 - y1 <= 1e-4:
        return None
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1

MANIFEST_CSV = WORK / "manifest.csv"
YOLO_DIR = WORK / "yolo"
YOLO_YAML = WORK / "fcd.yaml"

if MANIFEST_CSV.exists() and YOLO_YAML.exists():
    MANI = pd.read_csv(MANIFEST_CSV)
else:
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    for s in ("train", "val", "test"):
        (YOLO_DIR / "images" / s).mkdir(parents=True)
        (YOLO_DIR / "labels" / s).mkdir(parents=True)

    rows = []
    for key, doc_type in DOC_SETS:
        root = Path(DATA[key])
        by_key = collect_annotations(root)
        stem_index = defaultdict(list)
        for k in by_key:
            stem_index[k.split("/")[-1]].append(k)

        images = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)
        for p in tqdm(images, desc=doc_type):
            rel = p.relative_to(root)
            boxes = lookup(by_key, stem_index, norm_key(rel.parent, p.stem))
            if boxes is None:
                continue

            country = infer_country(rel)
            group = f"{doc_type}:{country or '/'.join(rel.parts[:-1][:2]) or 'root'}"
            split = split_for(country, group)

            try:
                with Image.open(p) as im:
                    W, H = im.size
            except Exception:
                continue

            lines = []
            for b in boxes or []:
                yb = yolo_box(b, W, H)
                if yb:
                    lines.append("0 %.6f %.6f %.6f %.6f" % yb)

            name = f"{doc_type}_{len(rows):06d}{p.suffix.lower()}"
            dst = YOLO_DIR / "images" / split / name
            try:
                os.symlink(p, dst)
            except OSError:
                shutil.copy(p, dst)

            (YOLO_DIR / "labels" / split / (Path(name).stem + ".txt")).write_text("\n".join(lines))
            rows.append(dict(
                path=str(p),
                yolo_name=name,
                split=split,
                source=doc_type,
                country=country or "unknown",
                group_id=group,
                matched=boxes is not None,
                n_boxes=len(lines),
                label=int(len(lines) > 0),
            ))

    MANI = pd.DataFrame(rows)
    if MANI.empty:
        raise RuntimeError("No images with matched annotations were found. Review the annotation parser and dataset folder structure.")

    MANI.to_csv(MANIFEST_CSV, index=False)
    with open(YOLO_YAML, "w") as f:
        yaml.safe_dump({
            "path": str(YOLO_DIR),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {0: "forged_char"},
        }, f)

audit = MANI.groupby("source").agg(
    images=("path", "size"),
    matched=("matched", "sum"),
    with_boxes=("label", "sum"),
    boxes=("n_boxes", "sum"),
)
audit["boxes_per_forged_image"] = (audit.boxes / audit.with_boxes.clip(lower=1)).round(2)
print(audit, "\n")
print(pd.crosstab(MANI.split, MANI.source, margins=True), "\n")
print(pd.crosstab(MANI.country, MANI.split), "\n")
print("groups shared between splits:", int((MANI.groupby("group_id").split.nunique() > 1).sum()))
for src, r in audit.iterrows():
    if r.with_boxes == 0:
        print(f"WARNING: no boxes parsed for {src}. Fix the parser for that dataset before training (see cell 4 output).")

# ===================== CELL 13 =====================
from ultralytics import YOLO

RUNS = WORK / "runs"
YOLO_DEVICE = 0 if DEVICE == "cuda" else "cpu"

def load_yolo(name):
    try:
        return YOLO(name)
    except Exception as e:
        print("could not load", name, "-> falling back to yolo11s.pt:", e)
        return YOLO("yolo11s.pt")

if P["run_overfit"]:
    OV = WORK / "yolo_overfit"
    if OV.exists():
        shutil.rmtree(OV)
    for s in ("train", "val"):
        (OV / "images" / s).mkdir(parents=True)
        (OV / "labels" / s).mkdir(parents=True)
    pool = MANI[(MANI.split == "train") & (MANI.n_boxes > 0)]
    sub = pool.sample(min(100, len(pool)), random_state=SEED)
    for r in sub.itertuples():
        stem = Path(r.yolo_name).stem
        for s in ("train", "val"):
            os.symlink(YOLO_DIR / "images" / "train" / r.yolo_name, OV / "images" / s / r.yolo_name)
            shutil.copy(YOLO_DIR / "labels" / "train" / (stem + ".txt"), OV / "labels" / s / (stem + ".txt"))
    with open(WORK / "overfit.yaml", "w") as f:
        yaml.safe_dump({"path": str(OV), "train": "images/train", "val": "images/val", "names": {0: "forged_char"}}, f)
    m = load_yolo("yolo26s.pt")
    m.train(
        data=str(WORK / "overfit.yaml"),
        imgsz=640,
        epochs=40,
        batch=4,
        device=YOLO_DEVICE,
        project=str(RUNS),
        name="overfit",
        exist_ok=True,
        plots=False,
        patience=100,
        workers=0,
        cache=False,
        verbose=False,
    )
    r = m.val(data=str(WORK / "overfit.yaml"), imgsz=640, batch=4, workers=0, plots=False, verbose=False)
    print("overfit mAP50:", round(float(r.box.map50), 3), "(should approach 1.0 if labels and pipeline are sane)")
else:
    print("overfit test skipped (P['run_overfit'] is False in FAST mode)")

# ===================== CELL 15 =====================
import gc

M1_DIR = ART / "m1_fcd_yolo26s"
M1_DIR.mkdir(parents=True, exist_ok=True)
RUN_M1 = RUNS / "m1"
last_ckpt = RUN_M1 / "weights" / "last.pt"
results_csv = RUN_M1 / "results.csv"

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

safe_imgsz = 640 if FAST else min(int(P["yolo_imgsz"]), 800)
safe_batch = 2 if safe_imgsz >= 800 else min(int(P["yolo_batch"]), 4)
safe_workers = 0

if EXISTING_M1:
    M1_BEST = Path(EXISTING_M1)
    print("using existing weights:", M1_BEST)
else:
    M1_BEST = RUN_M1 / "weights" / "best.pt"
    finished = results_csv.exists() and len(pd.read_csv(results_csv)) >= P["yolo_epochs"]
    if finished:
        print("M1 training already finished")
    elif last_ckpt.exists():
        try:
            YOLO(str(last_ckpt)).train(
                resume=True,
                imgsz=safe_imgsz,
                batch=safe_batch,
                workers=safe_workers,
                cache=False,
                amp=True,
                plots=False,
            )
        except Exception as e:
            print("resume not possible:", e)
    else:
        model = load_yolo("yolo26s.pt")
        model.train(
            data=str(YOLO_YAML),
            imgsz=safe_imgsz,
            epochs=P["yolo_epochs"],
            batch=safe_batch,
            patience=P["yolo_patience"],
            close_mosaic=P["yolo_close_mosaic"],
            fraction=P["yolo_fraction"],
            device=YOLO_DEVICE,
            project=str(RUNS),
            name="m1",
            exist_ok=True,
            workers=safe_workers,
            cache=False,
            amp=True,
            seed=SEED,
            plots=False,
        )

if M1_BEST.exists():
    shutil.copy2(M1_BEST, M1_DIR / "best.pt")

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("best weights:", M1_BEST, M1_BEST.exists())

# ===================== CELL 17 =====================
import gc
import onnxruntime as ort

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

eval_imgsz = 640 if FAST else min(int(P["yolo_imgsz"]), 800)
eval_batch = 2 if eval_imgsz >= 800 else 4

model = YOLO(str(M1_BEST))

def box_metrics(m):
    return dict(
        precision=float(m.box.mp),
        recall=float(m.box.mr),
        map50=float(m.box.map50),
        map50_95=float(m.box.map),
    )

val_m = model.val(data=str(YOLO_YAML), split="val", imgsz=eval_imgsz, batch=eval_batch, workers=0, device=YOLO_DEVICE, plots=False, verbose=False)
metrics = {"val": box_metrics(val_m)}

if results_csv.exists():
    hist = pd.read_csv(results_csv)
    hist.columns = [c.strip() for c in hist.columns]
    print(
        "best mAP50-95 during training:",
        round(float(hist["metrics/mAP50-95(B)"].max()), 4),
        "| after reload:",
        round(metrics["val"]["map50_95"], 4),
    )
    shutil.copy(results_csv, M1_DIR / "results.csv")

test_m = model.val(data=str(YOLO_YAML), split="test", imgsz=eval_imgsz, batch=eval_batch, workers=0, device=YOLO_DEVICE, plots=False, verbose=False)
metrics["test"] = box_metrics(test_m)

try:
    f1 = val_m.box.f1_curve.mean(0)
    M1_CONF = float(val_m.box.px[int(f1.argmax())])
except Exception:
    M1_CONF = 0.25

shutil.copy(M1_BEST, M1_DIR / "best.pt")
onnx_file = Path(YOLO(str(M1_BEST)).export(format="onnx", imgsz=eval_imgsz, opset=17, simplify=True, device=YOLO_DEVICE))
shutil.copy(onnx_file, M1_DIR / "best.onnx")

def first_tensor(o):
    if torch.is_tensor(o):
        return o
    if isinstance(o, dict):
        o = list(o.values())
    if isinstance(o, (list, tuple)):
        for v in o:
            t = first_tensor(v)
            if t is not None:
                return t
    return None

parity = None
try:
    core = YOLO(str(M1_BEST)).model.float().eval().cpu()
    x = torch.rand(1, 3, eval_imgsz, eval_imgsz)
    with torch.no_grad():
        ref = first_tensor(core(x)).numpy()
    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    parity = float(np.abs(ref - out).max()) if ref.shape == out.shape else None
    del core, sess, x, ref, out
except Exception as e:
    print("parity check failed to run:", e)

del model, val_m, test_m
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

metrics["onnx_max_abs_diff"] = parity
json.dump(metrics, open(M1_DIR / "metrics.json", "w"), indent=2)
json.dump({"conf_threshold": M1_CONF}, open(M1_DIR / "thresholds.json", "w"), indent=2)
json.dump(
    dict(
        model="yolo26s",
        task="forged character detection",
        imgsz=eval_imgsz,
        datasets=[SLUGS["fcd_p"], SLUGS["fcd_d"], SLUGS["fcd_v"]],
        splits={"train": ["canada", "ireland", "korea", "pakistan"], "val": ["australia", "japan"], "test": ["usa"]},
        group_overlap=int((MANI.groupby("group_id").split.nunique() > 1).sum()),
        params={k: P[k] for k in ("yolo_epochs", "yolo_batch", "yolo_fraction", "yolo_patience", "yolo_close_mosaic")},
        limitations=["forgeries are simulated", "weak on unseen templates"],
    ),
    open(M1_DIR / "model_card.json", "w"),
    indent=2,
)
print(json.dumps(metrics, indent=2), "\nconf threshold:", M1_CONF)

# ===================== CELL 19 =====================
import timm
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve
import onnxruntime as ort

def tpr_at_fpr(y, s, fpr_target):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))

def thr_at_fpr(y, s, fpr_target):
    fpr, _, thr = roc_curve(y, s)
    idx = max(int(np.searchsorted(fpr, fpr_target, side="right")) - 1, 0)
    return float(min(thr[idx], 1.0))

@torch.no_grad()
def predict_scores(model, loader):
    model.eval()
    ys, ss = [], []
    for x, y in loader:
        with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
            logits = model(x.to(DEVICE, non_blocking=True))
        ss.append(torch.softmax(logits.float(), 1)[:, 1].cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ss)

def make_loader(ds, batch, shuffle, workers):
    safe_w = 0 if DEVICE == "cpu" else min(int(workers), 2)
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=safe_w,
        drop_last=shuffle,
        pin_memory=DEVICE == "cuda",
        persistent_workers=safe_w > 0,
    )

def fit(name, model, train_ds, val_ds, out_dir, epochs, batch, lr, wd=0.05, warmup=0.1, label_smoothing=0.1, clip=1.0, resume=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(
            dict(
                name=name,
                epochs=epochs,
                batch=batch,
                lr=lr,
                weight_decay=wd,
                warmup=warmup,
                label_smoothing=label_smoothing,
                grad_clip=clip,
                seed=SEED,
                n_train=len(train_ds),
                n_val=len(val_ds),
            ),
            f,
        )
    model = model.to(DEVICE)
    train_loader = make_loader(train_ds, batch, True, P["workers"])
    val_loader = make_loader(val_ds, batch * 2, False, P["workers"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=warmup)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    start, best_auc, history = 0, -1.0, []
    last_path = out_dir / "last.pt"
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best_auc, history = ck["epoch"] + 1, ck["best_auc"], ck["history"]
        print(f"{name}: resumed at epoch {start}")
    for epoch in range(start, epochs):
        model.train()
        losses = []
        for x, y in tqdm(train_loader, desc=f"{name} {epoch + 1}/{epochs}", leave=False):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
                loss = F.cross_entropy(model(x), y, label_smoothing=label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        yv, sv = predict_scores(model, val_loader)
        auc = float(roc_auc_score(yv, sv))
        history.append(dict(epoch=epoch + 1, train_loss=float(np.mean(losses)), val_auc=auc))
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), out_dir / "best.pt")
        torch.save(
            dict(
                model=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch,
                best_auc=best_auc,
                history=history,
            ),
            last_path,
        )
        json.dump(history, open(out_dir / "history.json", "w"), indent=2)
        print(history[-1])
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=DEVICE))
    tail = [h["val_auc"] for h in history[-3:]]
    print(f"{name}: best val AUC {best_auc:.4f} | last 3 val AUCs {tail} | still rising: {len(tail) > 1 and tail[-1] > tail[0]}")
    return model, history

def evaluate(model, ds, batch=64):
    y, s = predict_scores(model, make_loader(ds, batch, False, P["workers"]))
    return dict(
        auc=float(roc_auc_score(y, s)),
        accuracy=float(((s > 0.5) == y).mean()),
        tpr_at_1pct_fpr=tpr_at_fpr(y, s, 0.01),
        tpr_at_10pct_fpr=tpr_at_fpr(y, s, 0.10),
    ), y, s

def export_onnx(model, path, input_shape):
    model = model.eval().cpu()
    dummy = torch.randn(1, *input_shape)
    kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kwargs)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = torch.randn(4, *input_shape)
    with torch.no_grad():
        ref = model(x).numpy()
    out = sess.run(None, {"input": x.numpy()})[0]
    model.to(DEVICE)
    return float(np.abs(ref - out).max())

def build_vit():
    return timm.create_model("vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained=True, num_classes=2)

def build_convnext():
    return timm.create_model("convnext_tiny", pretrained=True, num_classes=2)

print("shared trainer ready")

# ===================== CELL 21 =====================
import gc

def find_dir(root, name):
    for dp, dn, _ in os.walk(root):
        for d in dn:
            if d.lower() == name:
                return Path(dp) / d

au_dir, tp_dir = find_dir(DATA["casia"], "au"), find_dir(DATA["casia"], "tp")
print("authentic:", au_dir, "| tampered:", tp_dir)

SRC_RE = re.compile(r"([a-z]{3})_?(\d{5})")
parent = {}

def uf_find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def uf_union(a, b):
    ra, rb = uf_find(a), uf_find(b)
    if ra != rb:
        parent[rb] = ra

rows = []
for label, folder in ((0, au_dir), (1, tp_dir)):
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in IMG_EXT:
            toks = [a + b for a, b in SRC_RE.findall(p.stem.lower())] or [f"solo_{p.stem}"]
            for t in toks[1:]:
                uf_union(toks[0], t)
            rows.append(dict(path=str(p), label=label, first=toks[0]))

CASIA = pd.DataFrame(rows)
CASIA["group"] = CASIA["first"].map(uf_find)
sizes = CASIA.groupby("group").size()
print("images:", len(CASIA), "| groups:", len(sizes), "| largest group:", int(sizes.max()))

rng = np.random.default_rng(SEED)
targets = {"train": 0.70, "val": 0.15, "test": 0.15}
assigned = {k: 0 for k in targets}
mapping = {}
for g in rng.permutation(sizes.index.to_numpy()):
    s = max(targets, key=lambda k: targets[k] * len(CASIA) - assigned[k])
    mapping[g] = s
    assigned[s] += int(sizes[g])
CASIA["split"] = CASIA.group.map(mapping)
print("groups shared between splits:", int((CASIA.groupby("group").split.nunique() > 1).sum()))
print(pd.crosstab(CASIA.split, CASIA.label))

if P["casia_cap"]:
    parts = []
    for s, cap in zip(("train", "val", "test"), P["casia_cap"]):
        for lab in (0, 1):
            part = CASIA[(CASIA.split == s) & (CASIA.label == lab)]
            parts.append(part.sample(min(len(part), cap // 2), random_state=SEED))
    CASIA = pd.concat(parts)

def casia_train_aug(img, rng):
    img = jpeg(img, rng.integers(60, 96))
    if rng.random() < 0.3:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.3:
        g = rng.uniform(0.7, 1.4)
        img = (255 * (img / 255.0) ** g).astype(np.uint8)
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    return img

class CasiaDataset(Dataset):
    def __init__(self, table, train):
        self.paths, self.labels, self.train = table.path.tolist(), table.label.tolist(), train
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        img = read_bgr(self.paths[i])
        if img is None:
            img = np.zeros((224, 224, 3), np.uint8)
        img = casia_train_aug(img, np.random.default_rng()) if self.train else jpeg(img, 80)
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        return to_tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), MEAN_HALF, STD_HALF), self.labels[i]

M2_DIR = ART / "m2_vit_photo"
S1_DIR = M2_DIR / "stage1"
ds = {s: CasiaDataset(CASIA[CASIA.split == s], s == "train") for s in ("train", "val", "test")}
m2_s1, hist = fit("m2_stage1_casia", build_vit(), ds["train"], ds["val"], S1_DIR, P["casia_epochs"], batch=32, lr=2e-5)
s1_metrics, _, _ = evaluate(m2_s1, ds["test"])
json.dump(s1_metrics, open(S1_DIR / "metrics.json", "w"), indent=2)
print("CASIA test:", s1_metrics)

del m2_s1, ds, CASIA
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ===================== CELL 23 =====================
from insightface.app import FaceAnalysis

PROVIDERS = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]

class FaceEngine:
    def __init__(self):
        self.app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=PROVIDERS)
        self.app.prepare(ctx_id=0 if DEVICE == "cuda" else -1, det_size=(640, 640), det_thresh=0.3)
    def faces(self, img_bgr, det_size=640):
        self.app.det_model.input_size = (det_size, det_size)
        return self.app.get(img_bgr)
    def largest(self, img_bgr, det_size=640):
        found = self.faces(img_bgr, det_size)
        if not found:
            return None
        return max(found, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    def embed(self, img_bgr, det_size=640):
        f = self.largest(img_bgr, det_size)
        return None if f is None else f.normed_embedding

FACE = FaceEngine()
test_img = np.full((320, 320, 3), 127, np.uint8)
print("providers:", PROVIDERS, "| face on blank image:", FACE.largest(test_img, 320))

# ===================== CELL 25 =====================
import gc

def crop_square(img, cx, cy, side, out):
    s = out / side
    M = np.array([[s, 0, out / 2 - s * cx], [0, s, out / 2 - s * cy]], dtype=np.float32)
    return cv2.warpAffine(img, M, (out, out), flags=cv2.INTER_CUBIC if s > 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def portrait_crop(img, face, out=224, margin=0.6):
    x1, y1, x2, y2 = face.bbox
    side = max(x2 - x1, y2 - y1) * (1 + margin)
    crop = crop_square(img, (x1 + x2) / 2, (y1 + y2) / 2, side, out)
    return jpeg(crop, 95), ((x2 - x1) * out / side, (y2 - y1) * out / side)

def paste_face(dst, donor, cx, cy, w, h, rng):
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

def build_portraits(split, n):
    out_dir = WORK / "portraits" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    index_csv = out_dir / "index.csv"
    if index_csv.exists():
        return pd.read_csv(index_csv)
    pool = MANI[MANI.split == split].sample(frac=1, random_state=SEED)
    rows = []
    bar = tqdm(total=n, desc=f"portraits {split}")
    for r in pool.itertuples():
        if len(rows) >= n:
            break
        img = read_bgr(r.path)
        if img is None:
            continue
        face = FACE.largest(img, det_size=1280)
        if face is None or (face.bbox[2] - face.bbox[0]) < 24:
            continue
        crop, (w, h) = portrait_crop(img, face)
        p = out_dir / f"{len(rows):05d}.png"
        cv2.imwrite(str(p), crop)
        rows.append(dict(path=str(p), w=w, h=h, source=r.source, country=r.country, doc=r.path))
        bar.update(1)
    bar.close()
    out = pd.DataFrame(rows)
    out.to_csv(index_csv, index=False)
    return out

PORTRAITS = {s: build_portraits(s, n) for s, n in zip(("train", "val", "test"), P["portrait_docs"])}
print({s: len(v) for s, v in PORTRAITS.items()})

cel_dir, part_csv = None, None
for dp, dn, fn in os.walk(DATA["celeba"]):
    if len(fn) > 100000:
        cel_dir = Path(dp)
    if "list_eval_partition.csv" in fn:
        part_csv = Path(dp) / "list_eval_partition.csv"
part = pd.read_csv(part_csv)
CELEBA = {s: [cel_dir / f for f in part.loc[part.iloc[:, 1] == i, part.columns[0]]] for i, s in enumerate(("train", "val", "test"))}
print({s: len(v) for s, v in CELEBA.items()})

def light_aug(img, rng):
    if rng.random() < 0.5:
        img = jpeg(img, rng.integers(70, 99))
    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    return img

class PortraitTamperDataset(Dataset):
    def __init__(self, records, celeba, train):
        self.records, self.celeba, self.train = records, celeba, train
    def __len__(self):
        return 2 * len(self.records)
    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.train else i)
        rec = self.records[i // 2]
        img = read_bgr(rec["path"])
        label = i % 2
        if label == 1:
            donor = None
            for _ in range(5):
                donor = read_bgr(pick(rng, self.celeba))
                if donor is not None:
                    break
            if donor is not None:
                img = paste_face(img, donor[35:195, 20:158], 112, 112, rec["w"], rec["h"], rng)
        elif rng.random() < 0.5:
            img = paste_face(img, img[42:182, 42:182].copy(), 112, 112, rec["w"], rec["h"], rng)
        if self.train:
            img = light_aug(img, rng)
        return to_tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), MEAN_HALF, STD_HALF), label

S2_DIR = M2_DIR / "stage2"
ds2 = {s: PortraitTamperDataset(PORTRAITS[s].to_dict("records"), CELEBA[s], s == "train") for s in ("train", "val", "test")}
vit = build_vit()
s1_best = S1_DIR / "best.pt"
if s1_best.exists():
    vit.load_state_dict(torch.load(s1_best, map_location="cpu"))
m2_model, hist2 = fit("m2_stage2_portrait", vit, ds2["train"], ds2["val"], S2_DIR, P["portrait_epochs"], batch=32, lr=2e-5)
val_metrics, yv, sv = evaluate(m2_model, ds2["val"])
test_metrics, _, _ = evaluate(m2_model, ds2["test"])
shutil.copy(S2_DIR / "best.pt", M2_DIR / "best.pt")
diff = export_onnx(m2_model, M2_DIR / "best.onnx", (3, 224, 224))
json.dump(dict(val=val_metrics, test=test_metrics, onnx_max_abs_diff=diff), open(M2_DIR / "metrics.json", "w"), indent=2)
json.dump(dict(thr_fpr_10pct=thr_at_fpr(yv, sv, 0.10), thr_fpr_1pct=thr_at_fpr(yv, sv, 0.01)), open(M2_DIR / "thresholds.json", "w"), indent=2)
json.dump(
    dict(
        model="vit_base_patch16_224.augreg_in21k_ft_in1k",
        stages=["casia2", "fcd portraits + celeba paste"],
        datasets=[SLUGS["casia"], SLUGS["celeba"]],
        limitations=["tampering is synthetic seamlessClone pastes"],
    ),
    open(M2_DIR / "model_card.json", "w"),
    indent=2,
)
print("val:", val_metrics, "\ntest (held-out template):", test_metrics, "\nonnx diff:", diff)

del m2_model, vit, ds2, PORTRAITS, CELEBA
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ===================== CELL 27 =====================
from rapidfuzz import fuzz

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
    for ch in "\u00ab\u2039\u3008\uff1c":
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
    fails = int(not field_ok(doc_no, l2[9], False))
    fails += int(not field_ok(dob, l2[19], True))
    fails += int(not field_ok(exp, l2[27], True))
    if L == 44 and kind == "passport":
        pn, pn_chk = l2[28:42], l2[42]
        pn_ok = pn_chk in "<0" if set(pn) == {"<"} else field_ok(pn, pn_chk, False)
        comp = l2[0:9] + fix_digits(l2[9]) + dob + fix_digits(l2[19]) + exp + fix_digits(l2[27]) + pn + fix_digits(l2[42])
        last = fix_digits(l2[43])
        fails += int(not pn_ok) + int(not (last.isdigit() and check_digit(comp) == int(last)))
    sur, _, giv = l1[5:L].partition("<<")
    region = (min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3]))
    return dict(
        kind=kind,
        length=L,
        doc_no=doc_no.replace("<", ""),
        nat=nat.replace("<", ""),
        dob=dob,
        exp=exp,
        sex=sex,
        surname=sur.replace("<", " ").strip(),
        given=giv.replace("<", " ").strip(),
        fails=fails,
        region=region,
    )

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
    blob = " ".join(texts).upper()
    squeezed = blob.replace(" ", "")
    dates = printed_dates(texts)
    mism = int(m["dob"] not in dates) + int(m["exp"] not in dates)
    if len(m["doc_no"]) >= 5:
        mism += int(fuzz.partial_ratio(m["doc_no"], squeezed) < 85)
    if m["surname"]:
        mism += int(fuzz.partial_ratio(m["surname"].upper(), blob) < 80)
    if m["sex"] in ("M", "F"):
        mism += int(re.search(rf"\b{m['sex']}\b", blob) is None)
    if m["nat"]:
        mism += int(m["nat"] not in squeezed)
    return mism

def m3_rules(ocr):
    m = parse_mrz(ocr)
    if m is None:
        return dict(mrz_legible=0, mrz_checkdigit_fail_count=np.nan, mrz_printed_mismatch_count=np.nan), None
    texts = printed_texts(ocr, m["region"])
    return dict(mrz_legible=1, mrz_checkdigit_fail_count=m["fails"], mrz_printed_mismatch_count=printed_mismatches(m, texts)), m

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

print("MRZ self-test:", selftest_mrz())

# ===================== CELL 29 =====================
from rapidocr_onnxruntime import RapidOCR

OCR = RapidOCR()

def run_ocr(img, max_side=1600):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1.0 else img
    res, _ = OCR(small)
    out = []
    for box, text, score in res or []:
        pts = np.array(box, dtype=np.float32) / s
        x1, y1 = pts.min(0)
        x2, y2 = pts.max(0)
        out.append(dict(text=str(text), score=float(score), box=(float(x1), float(y1), float(x2), float(y2))))
    return out

def ocr_fields(ocr):
    return [o for o in ocr if o["score"] >= 0.5 and (o["box"][2] - o["box"][0]) >= 16 and (o["box"][3] - o["box"][1]) >= 8]

def letterbox(img, W=256, H=128):
    canvas = np.full((H, W, 3), 127, np.uint8)
    h, w = img.shape[:2]
    if h < 1 or w < 1:
        return canvas
    s = min(W / w, H / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y0, x0 = (H - nh) // 2, (W - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = r
    return canvas

def field_crop(img, box, pad=4):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(int(x1) - pad, 0), max(int(y1) - pad, 0)
    x2, y2 = min(int(x2) + pad, W), min(int(y2) + pad, H)
    return letterbox(img[y1:y2, x1:x2])

def forged_boxes_px(row, W, H):
    lab = YOLO_DIR / "labels" / row.split / (Path(row.yolo_name).stem + ".txt")
    out = []
    if lab.exists():
        for line in lab.read_text().splitlines():
            v = line.split()
            if len(v) == 5:
                xc, yc, w, h = (float(x) for x in v[1:])
                out.append(((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H))
    return out

def gt_inside_ratio(field, gt):
    ix = max(0.0, min(field[2], gt[2]) - max(field[0], gt[0]))
    iy = max(0.0, min(field[3], gt[3]) - max(field[1], gt[1]))
    return ix * iy / max((gt[2] - gt[0]) * (gt[3] - gt[1]), 1e-6)

def build_text_crops(split, n_docs):
    out_dir = WORK / "text_crops" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    index_csv = out_dir / "index.csv"
    if index_csv.exists():
        return pd.read_csv(index_csv)
    pool = MANI[MANI.split == split]
    pos, neg = pool[pool.label == 1], pool[pool.label == 0]
    n_pos = min(n_docs // 2, len(pos))
    n_neg = min(n_docs - n_pos, len(neg))
    docs = pd.concat([pos.sample(n_pos, random_state=SEED), neg.sample(n_neg, random_state=SEED)])
    rows = []
    for r in tqdm(docs.itertuples(), total=len(docs), desc=f"ocr {split}"):
        img = read_bgr(r.path)
        if img is None:
            continue
        H, W = img.shape[:2]
        gts = forged_boxes_px(r, W, H)
        for j, f in enumerate(ocr_fields(run_ocr(img))):
            label = int(any(gt_inside_ratio(f["box"], g) >= 0.5 for g in gts))
            p = out_dir / f"{r.Index}_{j}.png"
            cv2.imwrite(str(p), field_crop(img, f["box"]))
            rows.append(dict(path=str(p), label=label, country=r.country, doc=r.path))
    out = pd.DataFrame(rows)
    out.to_csv(index_csv, index=False)
    return out

def rebalance(table, ratio=3):
    pos, neg = table[table.label == 1], table[table.label == 0]
    kept = pd.concat([pos, neg.sample(min(len(neg), ratio * max(len(pos), 1)), random_state=SEED)])
    return kept.sample(frac=1, random_state=SEED)

TEXT = {s: build_text_crops(s, n) for s, n in zip(("train", "val", "test"), P["text_docs"])}
for s, t in TEXT.items():
    print(s, "crops:", len(t), "forged-field crops:", int(t.label.sum()))

if TEXT["train"].label.sum() == 0:
    raise RuntimeError("No forged-field crops in train. The FCD labels did not parse (see the cell 5 audit).")

# ===================== CELL 31 =====================
import gc

class CropDataset(Dataset):
    def __init__(self, table, train):
        self.paths, self.labels, self.train = table.path.tolist(), table.label.tolist(), train
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        img = read_bgr(self.paths[i])
        if img is None:
            img = np.full((128, 256, 3), 127, np.uint8)
        if self.train:
            rng = np.random.default_rng()
            if rng.random() < 0.5:
                img = jpeg(img, rng.integers(60, 98))
            if rng.random() < 0.3:
                img = cv2.GaussianBlur(img, (3, 3), 0)
            img = np.clip(img.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
        return to_tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), MEAN_IMNET, STD_IMNET), self.labels[i]

M3_DIR = ART / "m3_text"
M3_DIR.mkdir(parents=True, exist_ok=True)
ds3 = {
    "train": CropDataset(rebalance(TEXT["train"]), True),
    "val": CropDataset(rebalance(TEXT["val"]), False),
    "test": CropDataset(TEXT["test"], False),
}
m3_model, hist3 = fit("m3_text_tamper", build_convnext(), ds3["train"], ds3["val"], M3_DIR, P["text_epochs"], batch=64, lr=1e-4, wd=0.05)
m3_val, yv3, sv3 = evaluate(m3_model, ds3["val"])
m3_test, _, _ = evaluate(m3_model, ds3["test"])
shutil.copy(M3_DIR / "best.pt", M3_DIR / "best_weights.pt")
diff3 = export_onnx(m3_model, M3_DIR / "best.onnx", (3, 128, 256))
json.dump(dict(val=m3_val, test=m3_test, onnx_max_abs_diff=diff3), open(M3_DIR / "metrics.json", "w"), indent=2)
json.dump(dict(thr_fpr_10pct=thr_at_fpr(yv3, sv3, 0.10), thr_fpr_1pct=thr_at_fpr(yv3, sv3, 0.01)), open(M3_DIR / "thresholds.json", "w"), indent=2)
json.dump(
    dict(model="convnext_tiny", input="3x128x256 field crop", rules=["ICAO 9303 check digits", "printed vs MRZ"]),
    open(M3_DIR / "model_card.json", "w"),
    indent=2,
)
print("val:", m3_val, "\ntest:", m3_test, "\nonnx diff:", diff3)

del m3_model, ds3, TEXT
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ===================== CELL 33 =====================
LFW = Path(DATA["lfw"])
LFW_IMG, CSV = None, {}
for dp, dn, fn in os.walk(LFW):
    if LFW_IMG is None and len(dn) > 1000:
        LFW_IMG = Path(dp)
    for f in fn:
        if f.endswith(".csv"):
            CSV[f] = Path(dp) / f
print("images:", LFW_IMG, "| csv files:", sorted(CSV))

def lfw_path(name, num):
    return LFW_IMG / name / f"{name}_{int(num):04d}.jpg"

def load_pairs(prefix):
    pos = pd.read_csv(CSV[f"matchpairs{prefix}.csv"])
    neg = pd.read_csv(CSV[f"mismatchpairs{prefix}.csv"])
    out = [(lfw_path(r[0], r[1]), lfw_path(r[0], r[2]), 1) for r in pos.itertuples(index=False)]
    out += [(lfw_path(r[0], r[1]), lfw_path(r[2], r[3]), 0) for r in neg.itertuples(index=False)]
    return [t for t in out if t[0].exists() and t[1].exists()]

DEV_PAIRS, TEST_PAIRS = load_pairs("DevTrain"), load_pairs("DevTest")
print("dev pairs:", len(DEV_PAIRS), "| test pairs:", len(TEST_PAIRS))

def degrade(img, rng):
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

def embed_file(path, rng=None):
    img = read_bgr(path)
    if img is None:
        return None
    if rng is not None:
        img = degrade(img, rng)
    return FACE.embed(img, det_size=320)

def pair_scores(pairs, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for a, b, y in tqdm(pairs, desc="pairs"):
        ea, eb, ed = embed_file(a), embed_file(b), embed_file(b, rng)
        if ea is None or eb is None or ed is None:
            continue
        rows.append((float(ea @ eb), float(ea @ ed), y))
    return pd.DataFrame(rows, columns=["clean", "degraded", "label"])

dev_files = sorted({p for a, b, _ in DEV_PAIRS for p in (a, b)})
rng = np.random.default_rng(SEED)
clean_emb, deg_emb, ident = [], [], []
for p in tqdm(dev_files, desc="dev embeddings"):
    c, d = embed_file(p), embed_file(p, rng)
    if c is not None and d is not None:
        clean_emb.append(c)
        deg_emb.append(d)
        ident.append(p.parent.name)

clean_emb, deg_emb, ident = np.stack(clean_emb), np.stack(deg_emb), np.array(ident)
i = rng.integers(0, len(ident), P["lfw_extra_impostors"])
j = rng.integers(0, len(ident), P["lfw_extra_impostors"])
keep = ident[i] != ident[j]
imp = {
    "clean": (clean_emb[i[keep]] * clean_emb[j[keep]]).sum(1),
    "degraded": (clean_emb[i[keep]] * deg_emb[j[keep]]).sum(1),
}
print("impostor pairs used for thresholds:", int(keep.sum()))

THR = {k: {"far_0.1pct": float(np.quantile(v, 0.999)), "far_1pct": float(np.quantile(v, 0.99))} for k, v in imp.items()}
test_scores = pair_scores(TEST_PAIRS, SEED + 1)
M4_DIR = ART / "m4_face"
M4_DIR.mkdir(parents=True, exist_ok=True)
report = {}

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(5, 4))
for kind in ("clean", "degraded"):
    s, y = test_scores[kind].values, test_scores.label.values
    fpr, tpr, _ = roc_curve(y, s)
    ax.plot(fpr, tpr, label=f"{kind} (AUC {roc_auc_score(y, s):.4f})")
    t = THR[kind]["far_0.1pct"]
    report[kind] = dict(
        auc=float(roc_auc_score(y, s)),
        tar_at_far_0_1pct=float((s[y == 1] >= t).mean()),
        observed_far=float((s[y == 0] >= t).mean()),
        threshold=t,
    )
ax.set_xlabel("false accept rate")
ax.set_ylabel("true accept rate")
ax.set_xscale("log")
ax.legend()
fig.tight_layout()
fig.savefig(M4_DIR / "roc.png", dpi=150)
plt.close(fig)

FACE_THRESHOLD = THR["degraded"]["far_0.1pct"]
json.dump(dict(thresholds=THR, face_match_threshold=FACE_THRESHOLD, note="thresholds from impostor pairs of dev identities"), open(M4_DIR / "thresholds.json", "w"), indent=2)
json.dump(report, open(M4_DIR / "metrics.json", "w"), indent=2)
print(json.dumps(report, indent=2))

# ===================== CELL 35 =====================
import joblib

M2_DIR = ART / "m2_vit_photo"
M3_DIR = ART / "m3_text"
YOLO_DEVICE = 0 if DEVICE == "cuda" else "cpu"

def load_timm(name, path):
    m = timm.create_model(name, pretrained=False, num_classes=2)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(DEVICE).eval()

M1_BEST = Path(EXISTING_M1) if EXISTING_M1 else ART / "m1_fcd_yolo26s" / "best.pt"
M1 = YOLO(str(M1_BEST))
m1_thr = ART / "m1_fcd_yolo26s" / "thresholds.json"
M1_CONF = json.load(open(m1_thr))["conf_threshold"] if m1_thr.exists() else 0.25
M2 = load_timm("vit_base_patch16_224.augreg_in21k_ft_in1k", M2_DIR / "best.pt")
M3 = load_timm("convnext_tiny", M3_DIR / "best.pt")
FACE_THRESHOLD = json.load(open(ART / "m4_face" / "thresholds.json"))["face_match_threshold"]

@torch.no_grad()
def vit_prob(model, crop_bgr):
    x = to_tensor(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), MEAN_HALF, STD_HALF).unsqueeze(0).to(DEVICE)
    return float(torch.softmax(model(x).float(), 1)[0, 1])

@torch.no_grad()
def text_tamper_probs(model, doc, ocr, limit=96):
    fields = ocr_fields(ocr)[:limit]
    if not fields:
        return np.array([])
    xs = torch.stack([to_tensor(cv2.cvtColor(field_crop(doc, f["box"]), cv2.COLOR_BGR2RGB), MEAN_IMNET, STD_IMNET) for f in fields]).to(DEVICE)
    out = [torch.softmax(model(xs[i:i + 64]).float(), 1)[:, 1].cpu().numpy() for i in range(0, len(xs), 64)]
    return np.concatenate(out)

DEEPFAKE_ONNX = ""
DEEPFAKE_SIZE = 224
DEEPFAKE_FAKE_INDEX = 1
deepfake_sess = ort.InferenceSession(DEEPFAKE_ONNX, providers=PROVIDERS) if DEEPFAKE_ONNX and Path(DEEPFAKE_ONNX).exists() else None

def deepfake_prob(frames_bgr):
    if deepfake_sess is None or not frames_bgr:
        return float("nan")
    name = deepfake_sess.get_inputs()[0].name
    probs = []
    for fr in frames_bgr:
        f = FACE.largest(fr, det_size=640)
        if f is None:
            continue
        crop, _ = portrait_crop(fr, f, out=DEEPFAKE_SIZE)
        x = to_tensor(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), MEAN_HALF, STD_HALF).unsqueeze(0).numpy()
        logits = deepfake_sess.run(None, {name: x})[0][0]
        e = np.exp(logits - logits.max())
        probs.append(float((e / e.sum())[DEEPFAKE_FAKE_INDEX]))
    return float(np.mean(probs)) if probs else float("nan")

print("models loaded | M1 conf:", M1_CONF, "| face threshold:", round(FACE_THRESHOLD, 4), "| deepfake detector:", deepfake_sess is not None)

# ===================== CELL 37 =====================
def names_of(pairs):
    return sorted({p.parent.name for a, b, _ in pairs for p in (a, b)})

PERSON = {}
def person_images(name):
    if name not in PERSON:
        PERSON[name] = sorted((LFW_IMG / name).glob("*.jpg"))
    return PERSON[name]

POOL = {"val": names_of(DEV_PAIRS), "test": names_of(TEST_PAIRS)}
POOL2 = {s: [n for n in names if len(person_images(n)) >= 2] for s, names in POOL.items()}

def selfie_from_doc(doc, face, rng):
    x1, y1, x2, y2 = face.bbox
    side = max(x2 - x1, y2 - y1) * rng.uniform(2.2, 2.8)
    crop = crop_square(doc, (x1 + x2) / 2, (y1 + y2) / 2, side, 256)
    M = cv2.getRotationMatrix2D((128, 128), rng.uniform(-12, 12), rng.uniform(0.9, 1.15))
    crop = cv2.warpAffine(crop, M, (256, 256), borderMode=cv2.BORDER_REFLECT)
    crop = np.clip(crop.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
    crop = jpeg(cv2.GaussianBlur(crop, (3, 3), 0), rng.integers(55, 90))
    return np.clip(crop + rng.normal(0, rng.uniform(2, 6), crop.shape), 0, 255).astype(np.uint8)

def composite(row, split, rng):
    doc = read_bgr(row.path)
    if doc is None:
        return None
    face = FACE.largest(doc, det_size=1280)
    if face is None:
        return None
    scenario = str(rng.choice(["genuine", "impostor", "photo_swap"], p=[0.45, 0.30, 0.25]))
    x1, y1, x2, y2 = face.bbox
    if scenario == "genuine":
        selfie = selfie_from_doc(doc, face, rng)
    elif scenario == "impostor":
        selfie = read_bgr(pick(rng, person_images(pick(rng, POOL[split]))))
    else:
        imgs = person_images(pick(rng, POOL2[split]))
        order = rng.permutation(len(imgs))
        donor = read_bgr(imgs[order[0]])
        if donor is None:
            return None
        doc = paste_face(doc, donor[55:205, 60:190], (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * 1.05, (y2 - y1) * 1.15, rng)
        selfie = read_bgr(imgs[order[1]])
    if selfie is None:
        return None
    return doc, selfie, scenario, int(row.label)

FEATURES = [
    "yolo_max_conf", "yolo_num_boxes", "yolo_boxes_in_mrz",
    "photo_tamper_prob",
    "mrz_legible", "mrz_checkdigit_fail_count", "mrz_printed_mismatch_count",
    "text_tamper_max_prob", "text_tamper_mean_prob",
    "face_cosine", "doc_face_found", "selfie_face_found",
    "deepfake_prob",
]

def extract_features(doc, selfie, selfie_frames=None):
    feats, evidence = {}, {}
    ocr = run_ocr(doc)
    rules, mrz = m3_rules(ocr)
    feats.update(rules)
    H, W = doc.shape[:2]
    region = mrz["region"] if mrz else (0, 0.78 * H, W, H)
    inf_imgsz = 640 if FAST else min(int(P["yolo_imgsz"]), 800)
    res = M1.predict(doc, imgsz=inf_imgsz, conf=0.05, verbose=False, device=YOLO_DEVICE)[0]
    confs = res.boxes.conf.cpu().numpy()
    xyxy = res.boxes.xyxy.cpu().numpy()
    strong = confs >= M1_CONF
    mid_y = (xyxy[:, 1] + xyxy[:, 3]) / 2 if len(confs) else np.array([])
    feats["yolo_max_conf"] = float(confs.max()) if len(confs) else 0.0
    feats["yolo_num_boxes"] = int(strong.sum())
    feats["yolo_boxes_in_mrz"] = int((strong & (mid_y >= region[1] - 5) & (mid_y <= region[3] + 5)).sum()) if len(confs) else 0
    probs = text_tamper_probs(M3, doc, ocr)
    feats["text_tamper_max_prob"] = float(probs.max()) if len(probs) else np.nan
    feats["text_tamper_mean_prob"] = float(probs.mean()) if len(probs) else np.nan
    face = FACE.largest(doc, det_size=1280)
    sface = FACE.largest(selfie, det_size=640)
    feats["doc_face_found"] = int(face is not None)
    feats["selfie_face_found"] = int(sface is not None)
    feats["photo_tamper_prob"] = vit_prob(M2, portrait_crop(doc, face)[0]) if face is not None else np.nan
    feats["face_cosine"] = float(face.normed_embedding @ sface.normed_embedding) if face is not None and sface is not None else np.nan
    feats["deepfake_prob"] = deepfake_prob(selfie_frames)
    evidence["yolo_boxes"] = [[float(v) for v in b] + [float(c)] for b, c in zip(xyxy, confs) if c >= M1_CONF]
    evidence["mrz"] = None if mrz is None else {k: mrz[k] for k in ("kind", "doc_no", "nat", "dob", "exp", "sex", "surname", "given", "fails")}
    evidence["face_match"] = bool(feats["face_cosine"] >= FACE_THRESHOLD) if not np.isnan(feats["face_cosine"]) else None
    return feats, evidence

def build_features(split, n, csv_path, seed_offset):
    done = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    done_ids = set(done.composite_id) if len(done) else set()
    pool = MANI[MANI.split == split]
    pos, neg = pool[pool.label == 1], pool[pool.label == 0]
    n_pos = min(n // 2, len(pos))
    n_neg = min(n - n_pos, len(neg))
    docs = pd.concat([pos.sample(n_pos, random_state=SEED), neg.sample(n_neg, random_state=SEED)]).sample(frac=1, random_state=SEED)
    rows = done.to_dict("records") if len(done) else []
    for k, r in enumerate(tqdm(docs.itertuples(), total=len(docs), desc=f"composites {split}")):
        cid = f"{split}_{k}"
        if cid in done_ids:
            continue
        built = composite(r, split, np.random.default_rng(seed_offset + k))
        if built is None:
            continue
        doc, selfie, scenario, forged = built
        feats, _ = extract_features(doc, selfie)
        rows.append(dict(composite_id=cid, split=split, scenario=scenario, forged_text=forged, label=int(forged or scenario != "genuine"), **feats))
        if len(rows) % 25 == 0:
            pd.DataFrame(rows).to_csv(csv_path, index=False)
    out = pd.DataFrame(rows)
    out.to_csv(csv_path, index=False)
    return out

M5_DIR = ART / "m5_fusion"
M5_DIR.mkdir(parents=True, exist_ok=True)
FEAT_TRAIN = build_features("val", P["fusion_docs"][0], M5_DIR / "features_train.csv", 10_000)
FEAT_TEST = build_features("test", P["fusion_docs"][1], M5_DIR / "features_test.csv", 20_000)
print(len(FEAT_TRAIN), len(FEAT_TEST))
print(pd.crosstab(FEAT_TRAIN.scenario, FEAT_TRAIN.label))

if FEAT_TRAIN.label.nunique() < 2:
    raise RuntimeError("Fusion data has a single class. Check the cell 5 audit: the FCD split needs both forged and clean documents.")

# ===================== CELL 39 =====================
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve

LGB = dict(
    objective="binary",
    num_leaves=15,
    learning_rate=0.05,
    n_estimators=400,
    min_child_samples=5,
    subsample=0.9,
    subsample_freq=1,
    colsample_bytree=0.9,
    random_state=SEED,
    verbose=-1,
)

def fit_calibrator(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    if len(y) >= 1000:
        return IsotonicRegression(out_of_bounds="clip").fit(p, y)
    return LogisticRegression().fit(np.log(p / (1 - p)).reshape(-1, 1), y)

def apply_calibrator(cal, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    if isinstance(cal, IsotonicRegression):
        return cal.predict(p)
    return cal.predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]

X_tr, y_tr = FEAT_TRAIN[FEATURES], FEAT_TRAIN["label"]
X_te, y_te = FEAT_TEST[FEATURES], FEAT_TEST["label"].values
oof = np.zeros(len(X_tr))
iters = []

for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr):
    m = lgb.LGBMClassifier(**LGB)
    m.fit(
        X_tr.iloc[tr_i],
        y_tr.iloc[tr_i],
        eval_set=[(X_tr.iloc[va_i], y_tr.iloc[va_i])],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    oof[va_i] = m.predict_proba(X_tr.iloc[va_i])[:, 1]
    iters.append(m.best_iteration_ or LGB["n_estimators"])

n_trees = max(int(np.mean(iters)), 20)
print("cv auc:", round(roc_auc_score(y_tr, oof), 4), "| trees:", n_trees)

final = lgb.LGBMClassifier(**{**LGB, "n_estimators": n_trees}).fit(X_tr, y_tr)
CAL = fit_calibrator(oof, y_tr.values)
cal_oof = apply_calibrator(CAL, oof)
OP = dict(review=float(np.quantile(cal_oof[y_tr.values == 0], 0.90)), reject=float(np.quantile(cal_oof[y_tr.values == 0], 0.99)))
p_te = apply_calibrator(CAL, final.predict_proba(X_te)[:, 1])

metrics = dict(
    auc=float(roc_auc_score(y_te, p_te)),
    brier=float(brier_score_loss(y_te, p_te)),
    tpr_at_review=float((p_te[y_te == 1] >= OP["review"]).mean()),
    fpr_at_review=float((p_te[y_te == 0] >= OP["review"]).mean()),
    tpr_at_reject=float((p_te[y_te == 1] >= OP["reject"]).mean()),
    fpr_at_reject=float((p_te[y_te == 0] >= OP["reject"]).mean()),
    calibrator="isotonic" if isinstance(CAL, IsotonicRegression) else "platt",
    n_train=len(X_tr),
    n_test=len(X_te),
)

GROUPS = {
    "M1_yolo": ["yolo_max_conf", "yolo_num_boxes", "yolo_boxes_in_mrz"],
    "M2_photo": ["photo_tamper_prob"],
    "M3_rules": ["mrz_legible", "mrz_checkdigit_fail_count", "mrz_printed_mismatch_count"],
    "M3_text_classifier": ["text_tamper_max_prob", "text_tamper_mean_prob"],
    "M4_face": ["face_cosine", "doc_face_found", "selfie_face_found"],
}

ablation = {}
for g, cols in GROUPS.items():
    keep = [f for f in FEATURES if f not in cols]
    a = lgb.LGBMClassifier(**{**LGB, "n_estimators": n_trees}).fit(X_tr[keep], y_tr)
    ablation[g] = float(roc_auc_score(y_te, a.predict_proba(X_te[keep])[:, 1]))
metrics["test_auc_without_module"] = ablation

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

frac_pos, mean_pred = calibration_curve(y_te, p_te, n_bins=8, strategy="quantile")
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
ax[0].plot(mean_pred, frac_pos, marker="o")
ax[0].plot([0, 1], [0, 1], linestyle="--")
ax[0].set_xlabel("predicted probability")
ax[0].set_ylabel("observed fraud rate")
ax[0].set_title("reliability")
fpr, tpr, _ = roc_curve(y_te, p_te)
ax[1].plot(fpr, tpr)
ax[1].set_xlabel("false positive rate")
ax[1].set_ylabel("true positive rate")
ax[1].set_title(f"ROC (AUC {metrics['auc']:.3f})")
fig.tight_layout()
fig.savefig(M5_DIR / "fusion_plots.png", dpi=150)
plt.close(fig)

final.booster_.save_model(str(M5_DIR / "fusion.txt"))
joblib.dump(CAL, M5_DIR / "calibrator.pkl")
json.dump(dict(review=OP["review"], reject=OP["reject"], face_match_threshold=FACE_THRESHOLD, features=FEATURES), open(M5_DIR / "thresholds.json", "w"), indent=2)
json.dump(metrics, open(M5_DIR / "metrics.json", "w"), indent=2)
print(json.dumps(metrics, indent=2), "\noperating points:", OP)
FUSION = lgb.Booster(model_file=str(M5_DIR / "fusion.txt"))

# ===================== CELL 41 =====================
def decide(p, liveness_pass):
    if liveness_pass < 1:
        return "reject"
    if p >= OP["reject"]:
        return "reject"
    if p >= OP["review"]:
        return "review"
    return "pass"

def screen(doc_bgr, selfie_bgr, liveness_pass=1.0, selfie_frames=None):
    feats, evidence = extract_features(doc_bgr, selfie_bgr, selfie_frames)
    x = pd.DataFrame([feats])[FEATURES]
    raw = float(FUSION.predict(x)[0])
    p = float(apply_calibrator(CAL, [raw])[0])
    return dict(decision=decide(p, liveness_pass), fraud_probability=round(p, 4), features=feats, evidence=evidence)

demo = None
for r in MANI[MANI.split == "test"].itertuples():
    built = composite(r, "test", np.random.default_rng(7))
    if built is not None:
        demo = built
        break

doc, selfie, scenario, forged = demo
out = screen(doc, selfie)
print("ground truth -> scenario:", scenario, "| forged text:", forged)
print(json.dumps(out, indent=2, default=float))
vis = doc.copy()
for x1, y1, x2, y2, c in out["evidence"]["yolo_boxes"]:
    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
cv2.imwrite(str(ART / "demo_result.jpg"), vis)

# ===================== CELL 43 =====================
json.dump(
    dict(
        limitations=[
            "FCD forgeries are simulated, not real criminal forgeries",
            "Fusion training documents are composites built from Kaggle images at train time",
            "Genuine selfies in the composites are augmented crops of the document portrait, so face_cosine for genuine pairs is optimistic",
            "Liveness is challenge-based in the browser (MediaPipe); no liveness dataset was verified",
            "Deepfake detector is optional and absent from fusion training",
            "Probabilities are calibrated to the synthetic class prior; operating points are set by false positive rate",
            "M1 is weak on unseen templates (see m1 metrics.json)",
        ]
    ),
    open(ART / "limitations.json", "w"),
    indent=2,
)

archive = shutil.make_archive(str(WORK / "nextgen_artifacts"), "zip", ART)
print("artifacts zipped:", archive, f"({Path(archive).stat().st_size / 1e6:.1f} MB)")
for p in sorted(ART.rglob("*")):
    if p.is_file() and p.suffix in (".pt", ".onnx", ".txt", ".pkl", ".json", ".csv", ".png"):
        print(" ", p.relative_to(ART))

if not ON_KAGGLE:
    from google.colab import files
    files.download(archive)
