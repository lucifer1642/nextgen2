"""
Download the ONNX model weights that are too large for git.

    python scripts/fetch_models.py

Files that already exist are skipped, so this is safe to run on a machine that
already has the models. Sources:
  * the project's own trained models: GitHub release `models-v1` of this repo
  * face detection/recognition (InsightFace buffalo_l, non-commercial research
    licence): downloaded from InsightFace's own release, not republished here
"""
import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = os.environ.get("MODELS_REPO", "lucifer1642/nextgen2")
TAG = os.environ.get("MODELS_TAG", "models-v1")
REL = f"https://github.com/{REPO}/releases/download/{TAG}"

OWN = {  # release asset name -> path in the project
    "fcd_yolo_v2.onnx": "models/fcd_yolo/weights/best.onnx",   # fcd-v2 (640px tiles); fcd_yolo.onnx is the old v1
    "vit_casia2.onnx": "models/vit_casia2/weights/best.onnx",
    "portrait_tamper.onnx": "models/portrait_tamper/weights/best.onnx",
    "text_tamper.onnx": "models/text_tamper/weights/best.onnx",
    "deepfake_vit.onnx": "models/deepfake/deepfake_vit.onnx",
}
BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
BUFFALO = {"det_10g.onnx": "models/face/buffalo_l/det_10g.onnx",
           "w600k_r50.onnx": "models/face/buffalo_l/w600k_r50.onnx"}


def get(url):
    print(f"  downloading {url}", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "fetch-models"})) as r:
        return r.read()


def save(rel, data):
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(p)
    print(f"  saved {rel} ({len(data) / 1e6:.0f} MB)", flush=True)


def main():
    for asset, rel in OWN.items():
        if (ROOT / rel).exists():
            print(f"  ok {rel}")
            continue
        save(rel, get(f"{REL}/{asset}"))

    missing = {k: v for k, v in BUFFALO.items() if not (ROOT / v).exists()}
    if missing:
        z = zipfile.ZipFile(io.BytesIO(get(BUFFALO_URL)))
        for name in z.namelist():
            base = name.rsplit("/", 1)[-1]
            if base in missing:
                save(missing.pop(base), z.read(name))
        if missing:
            sys.exit(f"buffalo_l.zip did not contain {sorted(missing)}")
    else:
        print("  ok face models")
    print("models ready")


if __name__ == "__main__":
    main()
