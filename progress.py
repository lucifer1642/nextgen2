"""Live training progress for NextGen ID Screening.

    python progress.py          refresh every 10 s (Ctrl+C to stop)
    python progress.py --once   print once

Reads the real logs and outputs under models/ (history.json, feature CSVs, metrics files).
"""
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
M = ROOT / "models"
EPOCHS = {"portrait_tamper": 8, "text_tamper": 8}
FUSION_N = (200, 100)
DEFAULT_EPOCH_SEC = 420          # first-epoch guess before any epoch has finished
os.system("")                    # enable ANSI colours on Windows terminals


def jload(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return default


def mtime(p):
    return Path(p).stat().st_mtime if Path(p).exists() else None


def rows(p):
    try:
        return max(sum(1 for _ in open(p, encoding="utf-8")) - 1, 0)
    except Exception:
        return 0


def bar(frac, width=28):
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    return "\033[92m" + "█" * n + "\033[90m" + "░" * (width - n) + "\033[0m"


def fmt(sec):
    if sec is None:
        return "  --  "
    sec = max(int(sec), 0)
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:2d}m{sec % 60:02d}s"


def epoch_task(key, label):
    d = M / key / "results"
    hist = jload(d / "history.json", []) or []
    total = EPOCHS[key]
    done_file = d / "metrics.json"
    if done_file.exists() and (M / key / "weights" / "best.onnx").exists():
        m = jload(done_file, {})
        test = m.get("test_heldout_identities", m.get("test", {}))
        return dict(label=label, frac=1.0, status=f"done  test AUC {test.get('auc', 0):.3f}", left=0)
    log = d / "train_log.txt"
    if not log.exists():
        return dict(label=label, frac=0.0, status="queued", left=None)
    secs = [h.get("seconds", DEFAULT_EPOCH_SEC) for h in hist]
    per = sum(secs) / len(secs) if secs else DEFAULT_EPOCH_SEC
    last = mtime(d / "history.json") or mtime(log)
    in_epoch = min((time.time() - last) / per, 0.97) if last else 0
    frac = (len(hist) + in_epoch) / (total + 0.3)          # +0.3 epoch for test, ONNX, plots
    left = (total - len(hist) - in_epoch + 0.3) * per
    st = f"epoch {min(len(hist) + 1, total)}/{total}"
    if hist:
        st += f"  val AUC {hist[-1]['val_auc']:.3f}  best {max(h['val_auc'] for h in hist):.3f}"
    return dict(label=label, frac=frac, status=st, left=left)


def fusion_task():
    d = M / "fusion"
    if (d / "results" / "metrics.json").exists() and (d / "fusion.txt").exists():
        m = jload(d / "results" / "metrics.json", {})
        return dict(label="Fusion (LightGBM)", frac=1.0, status=f"done  test AUC {m.get('test_auc', 0):.3f}", left=0)
    tr, te = rows(d / "data" / "features_train.csv"), rows(d / "data" / "features_test.csv")
    if not (d / "results" / "train_log.txt").exists():
        return dict(label="Fusion (LightGBM)", frac=0.0, status="queued", left=None)
    n = tr + te
    total = sum(FUSION_N)
    start = mtime(d / "results" / "train_log.txt")
    rate = None
    if n >= 25:
        first = min(x for x in (mtime(d / "data" / "features_train.csv"), start) if x)
        rate = (time.time() - start) / n if start else None
    left = (total - n) * (rate or 5.0) + 30
    return dict(label="Fusion (LightGBM)", frac=n / (total + 10), status=f"test cases {n}/{total}", left=left)


def simple_task(label, done_path, started, est_sec, done_status):
    if done_path():
        return dict(label=label, frac=1.0, status=done_status(), left=0)
    if not started():
        return dict(label=label, frac=0.0, status="queued", left=None)
    t0 = started()
    el = time.time() - t0
    return dict(label=label, frac=min(el / est_sec, 0.95), status="running", left=max(est_sec - el, 20))


def tasks():
    out = []
    df = jload(M / "deepfake" / "model_card.json", {}) or {}
    out.append(dict(label="Deepfake detector (pretrained)", frac=1.0 if "threshold" in df else 0.5,
                    status=f"done  threshold {df['threshold']:.3f}" if "threshold" in df else "calibrating on real faces",
                    left=0 if "threshold" in df else 180))
    out.append(epoch_task("portrait_tamper", "Portrait photo-swap model"))
    out.append(epoch_task("text_tamper", "Text-field tamper model"))
    out.append(fusion_task())
    fusion_done = (M / "fusion" / "results" / "composite_examples.png")
    out.append(simple_task("Face threshold (LFW)", lambda: (M / "face" / "thresholds.json").exists(),
                           lambda: mtime(fusion_done), 420,
                           lambda: "done  threshold {:.3f}".format(jload(M / "face" / "thresholds.json", {}).get("face_match_threshold", 0))))
    out.append(simple_task("Front-end production build", lambda: (ROOT / "frontend" / ".next" / "BUILD_ID").exists(),
                           lambda: None, 240, lambda: "done"))
    return out


def render():
    ts = tasks()
    pending = [t["left"] for t in ts if t["frac"] < 1]
    # sequential queue: sum remaining estimates (unknown queued steps use their typical duration)
    typical = {"Portrait photo-swap model": 8 * DEFAULT_EPOCH_SEC, "Text-field tamper model": 8 * 150,
               "Fusion (LightGBM)": 300 * 4, "Face threshold (LFW)": 420, "Front-end production build": 240,
               "Deepfake detector (pretrained)": 180}
    total_left = sum(t["left"] if t["left"] is not None else typical[t["label"]] for t in ts if t["frac"] < 1)
    overall = sum(t["frac"] for t in ts) / len(ts)
    lines = [f"\033[1mNextGen ID Screening: training progress\033[0m   {datetime.now():%H:%M:%S}", ""]
    for t in ts:
        mark = "\033[92m✔\033[0m" if t["frac"] >= 1 else ("\033[93m▶\033[0m" if t["status"] != "queued" else "\033[90m·\033[0m")
        lines.append(f" {mark} {t['label']:<31} {bar(t['frac'])} {t['frac'] * 100:5.1f}%  {fmt(t['left']) if t['frac'] < 1 else '      '}  {t['status']}")
    lines += ["", f"   {'Overall':<31} {bar(overall)} {overall * 100:5.1f}%",
              f"   Estimated time left: \033[1m{fmt(total_left)}\033[0m   (finish ≈ {datetime.now() + timedelta(seconds=total_left):%H:%M})"]
    return "\n".join(lines)


if __name__ == "__main__":
    if "--once" in sys.argv:
        print(render())
        sys.exit()
    try:
        while True:
            print("\033[2J\033[H" + render(), flush=True)
            time.sleep(10)
    except KeyboardInterrupt:
        pass
