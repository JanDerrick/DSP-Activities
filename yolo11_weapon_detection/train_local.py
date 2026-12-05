"""
Train YOLO11 on your own computer (VS Code, no Google Colab)
============================================================
Downloads your dataset from Roboflow (or uses one you already have), checks it,
trains a YOLO11 model on your GPU (or CPU), validates it, and copies the result
to  best.pt  in this folder, ready for  live_detect.py.

=====================  QUICK START  =====================
1. pip install -r requirements.txt            (see README.md for the full VS Code setup)
2. Put your Roboflow key in a file named .env   (copy .env.example)
3. Edit RF_WORKSPACE / RF_PROJECT / RF_VERSION below  (or pass --workspace etc.)
4. python train_local.py --info               check your setup (GPU, packages)
   python train_local.py --quick              2-minute test run of the whole pipeline
   python train_local.py                      the real training

No Roboflow key? Download the dataset ZIP from Roboflow (format YOLOv11), unzip it,
and run:   python train_local.py --data datasets/my_dataset/data.yaml

Search this file for ">>> CHANGE" to find the settings you may want to edit.
Every setting can also be given on the command line (python train_local.py --help).
"""

import argparse
import os
import shutil
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATASETS_DIR = PROJECT_DIR / "datasets"

# =====================================================================
# SETTINGS
# =====================================================================

# >>> CHANGE: your Roboflow dataset. Copy these three values from the
#     "Show download code" snippet on your dataset version page.
RF_WORKSPACE = "your-workspace-id"
RF_PROJECT = "your-project-id"
RF_VERSION = 1

# >>> CHANGE (optional): a dataset you already downloaded. Path to its data.yaml.
#     Leave it empty to download from Roboflow.
DATA_YAML = "datasets/my_dataset/data.yaml"  # or "" to download from Roboflow

# >>> CHANGE (optional): training settings
MODEL_SIZE = "s"   # n = fastest, s = balanced, m = more accurate. Use n if you have no NVIDIA GPU.
EPOCHS = 150
IMGSZ = 640        # keep equal to the size you resized to in Roboflow
BATCH = -1         # -1 = pick automatically for your GPU (recommended). Or a number like 8.
PATIENCE = 300      # stop early when there is no improvement for this many epochs
WORKERS = 4        # data loading processes. Use 0 if you see "paging file" or worker errors on Windows.

# The three things to detect, and words that may appear in your class names.
EXPECTED = {
    "handgun": ("handgun", "gun", "pistol", "firearm"),
    "knife": ("knife", "knives", "blade"),
    "bag": ("bag", "backpack", "handbag", "suitcase", "luggage"),
}

THRESHOLDS = (0.25, 0.40, 0.50, 0.60, 0.70)  # shown in the precision / recall table


# =====================================================================
# SETUP CHECKS
# =====================================================================

def print_info() -> None:
    """Print what is installed, so you can see problems before a long training run."""
    import importlib.metadata as md
    import platform

    print(f"Python        : {platform.python_version()} ({sys.executable})")
    print(f"Project folder: {PROJECT_DIR}")
    for name in ("ultralytics", "torch", "opencv-python", "opencv-python-headless", "roboflow", "numpy"):
        try:
            print(f"{name:14}: {md.version(name)}")
        except md.PackageNotFoundError:
            print(f"{name:14}: not installed")
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"GPU           : {torch.cuda.get_device_name(0)} ({p.total_memory / 1024 ** 3:.1f} GB)  -> training will use it")
        else:
            print("GPU           : none found for PyTorch -> training would run on the CPU (slow)")
            print("                If you have an NVIDIA GPU, install the CUDA build of PyTorch (see README.md).")
    except ImportError:
        print("GPU           : PyTorch not installed")
    try:
        md.version("opencv-python-headless")
        md.version("opencv-python")
        print("\nWARNING: both opencv-python and opencv-python-headless are installed. The live video window "
              "may not open.\n         Fix:  pip uninstall -y opencv-python-headless opencv-python   then   "
              "pip install opencv-python")
    except md.PackageNotFoundError:
        pass
    print("Roboflow key  :", "found" if _find_api_key(prompt=False) else
          "not found (put ROBOFLOW_API_KEY in .env, or use --data with a downloaded dataset)")
    print("Datasets      :", ", ".join(p.name for p in DATASETS_DIR.iterdir() if p.is_dir())
          if DATASETS_DIR.exists() and any(DATASETS_DIR.iterdir()) else "none downloaded yet")


def pick_device(requested: str):
    """Return (device_for_ultralytics, description)."""
    if requested:
        return requested, f"device {requested} (chosen by you)"
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return "0", f"NVIDIA GPU: {torch.cuda.get_device_name(0)} ({p.total_memory / 1024 ** 3:.1f} GB)"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps", "Apple GPU (mps)"
    return "cpu", "CPU only"


# =====================================================================
# DATASET
# =====================================================================

def _find_api_key(prompt: bool = True) -> str:
    """Roboflow key from the environment, then the .env file, then (optionally) a hidden prompt."""
    def clean(k: str) -> str:
        k = k.strip().strip('"').strip("'")
        return "" if k.lower().startswith("paste") else k

    key = clean(os.environ.get("ROBOFLOW_API_KEY", ""))
    if key:
        return key
    env_file = PROJECT_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                if name.strip() == "ROBOFLOW_API_KEY" and clean(value):
                    return clean(value)
    if prompt:
        from getpass import getpass
        try:
            return clean(getpass("Roboflow PRIVATE API key (typing is hidden): "))
        except (EOFError, KeyboardInterrupt):
            return ""
    return ""


def download_dataset(workspace: str, project: str, version: int, redownload: bool) -> Path:
    """Download from Roboflow in YOLOv11 format. Returns the path to data.yaml."""
    if workspace.startswith("your-") or project.startswith("your-"):
        raise SystemExit("Set RF_WORKSPACE, RF_PROJECT and RF_VERSION at the top of train_local.py "
                         "(or pass --workspace, --project, --rf-version).\n"
                         "No Roboflow key? Download the ZIP in YOLOv11 format, unzip it, and use "
                         "--data path\\to\\data.yaml")
    target = DATASETS_DIR / f"{project}-v{version}"
    if redownload and target.exists():
        shutil.rmtree(target)
    if (target / "data.yaml").exists():
        print(f"Dataset already downloaded, reusing it: {target}")
        return target / "data.yaml"

    key = _find_api_key()
    if not key:
        raise SystemExit("No Roboflow API key found. Create a file named .env next to this script with the line\n"
                         "    ROBOFLOW_API_KEY=your-private-key\n"
                         "(copy .env.example), or download the dataset ZIP and use --data.")
    try:
        from roboflow import Roboflow
    except ImportError:
        raise SystemExit("The roboflow package is not installed. Run:  pip install roboflow\n"
                         "(or download the dataset ZIP from Roboflow and use --data).")
    DATASETS_DIR.mkdir(exist_ok=True)
    print(f"Downloading {workspace}/{project} version {version} (YOLOv11 format)...")
    try:
        rf = Roboflow(api_key=key)
        data = rf.workspace(workspace).project(project).version(int(version)).download(
            "yolov11", location=str(target))
    except Exception as e:  # network, wrong key, wrong IDs...
        raise SystemExit(f"Roboflow download failed: {e}\n"
                         "Check: the PRIVATE API key, the workspace / project IDs, the version number "
                         "(copy them from 'Show download code' in Roboflow), and your internet connection.")
    return Path(data.location) / "data.yaml"


def check_dataset(data_yaml: Path) -> list:
    """Print classes, images and objects per class. Returns the concepts that are missing."""
    import yaml

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    raw = cfg.get("names", [])
    names = list(raw.values()) if isinstance(raw, dict) else list(raw)
    root = data_yaml.parent
    print(f"\nDataset : {root}")
    print(f"Classes ({len(names)}): {names}\n")

    train_counts, found_any = Counter(), False
    for split in ("train", "valid", "val", "test"):
        img_dir, lbl_dir = root / split / "images", root / split / "labels"
        if not img_dir.exists():
            continue
        found_any = True
        n_img = len([p for p in img_dir.iterdir() if p.is_file()])
        counts, empty = Counter(), 0
        for f in lbl_dir.glob("*.txt"):
            lines = [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
            empty += not lines
            for ln in lines:
                counts[int(float(ln.split()[0]))] += 1
        if split == "train":
            train_counts = counts
        print(f"{split:5} {n_img:5} images   ({empty} with no objects)")
        for i, n in sorted(counts.items()):
            label = names[i] if i < len(names) else f"class {i}"
            print(f"        {label:14} {n:6}  {'#' * min(n // 25, 40)}")
    if not found_any:
        print("(No train/valid/test folders next to data.yaml, so the object counts are skipped.)")

    print("\nDo the class names cover handgun, knife and bag?")
    missing = []
    for concept, words in EXPECTED.items():
        match = [n for n in names if any(w in n.lower() for w in words)]
        total = sum(train_counts.get(names.index(n), 0) for n in match)
        if not match:
            missing.append(concept)
        note = "   <- few examples, add more images" if found_any and match and total < 300 else ""
        counts_text = f"  ({total} training objects)" if found_any else ""
        print(f"  {'OK     ' if match else 'MISSING'} {concept:8} -> {match}{counts_text}{note}")
    if missing:
        print(f"\nWARNING: no class found for: {', '.join(missing)}. Fix the class names in Roboflow "
              "(Modify Classes) and generate a new version.")
    return missing


# =====================================================================
# RESULTS
# =====================================================================

def print_threshold_table(metrics) -> None:
    """Precision / recall per class at several confidence thresholds."""
    import numpy as np

    box = metrics.box
    try:
        px = np.asarray(box.px)
        print(f"\n{'class':12}" + "".join(f"  conf {t:.2f}" for t in THRESHOLDS) + "     (precision / recall)")
        for row, cls in enumerate(box.ap_class_index):
            cells = []
            for t in THRESHOLDS:
                j = int(np.argmin(np.abs(px - t)))
                cells.append(f"{box.p_curve[row][j]:.2f}/{box.r_curve[row][j]:.2f}")
            print(f"{metrics.names[int(cls)]:12}" + "".join(f"  {c:>9}" for c in cells))
        print("Use these to choose --weapon-conf and --conf in live_detect.py. For weapons a lower "
              "threshold (about 0.40) misses less but gives more false alarms.")
    except Exception as e:  # different Ultralytics versions expose the curves differently
        print(f"\nCould not read the per-threshold curves ({e}).")
        print(f"Overall precision {box.mp:.3f}, recall {box.mr:.3f}. See P_curve.png and R_curve.png in the results folder.")


def archive_old_best() -> None:
    best = PROJECT_DIR / "best.pt"
    if best.exists():
        old = PROJECT_DIR / f"best_{datetime.fromtimestamp(best.stat().st_mtime):%Y%m%d-%H%M%S}.pt"
        best.rename(old)
        print(f"Your previous best.pt was kept as {old.name}")


# =====================================================================
# MAIN
# =====================================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Train YOLO11 for handgun / knife / bag detection on this computer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--info", action="store_true", help="show what is installed (GPU, packages), then exit")
    p.add_argument("--check-only", action="store_true", help="download and check the dataset, then exit")
    p.add_argument("--quick", action="store_true",
                   help="tiny test run (1 epoch, small images, a few pictures) to check that everything works")
    p.add_argument("--data", default=DATA_YAML, help="path to a data.yaml you already have (skips Roboflow)")
    p.add_argument("--workspace", default=RF_WORKSPACE, help="Roboflow workspace ID")
    p.add_argument("--project", default=RF_PROJECT, help="Roboflow project ID")
    p.add_argument("--rf-version", type=int, default=RF_VERSION, help="Roboflow dataset version number")
    p.add_argument("--redownload", action="store_true", help="download the dataset again")
    p.add_argument("--model-size", default=MODEL_SIZE, choices=list("nsmlx"), help="YOLO11 size")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--imgsz", type=int, default=IMGSZ)
    p.add_argument("--batch", type=int, default=BATCH, help="-1 = automatic")
    p.add_argument("--patience", type=int, default=PATIENCE)
    p.add_argument("--workers", type=int, default=WORKERS)
    p.add_argument("--device", default="", help="0 = first NVIDIA GPU, cpu, mps (empty = automatic)")
    p.add_argument("--yes", action="store_true", help="do not ask before training on the CPU")
    p.add_argument("--no-predict", action="store_true", help="skip saving example predictions")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.chdir(PROJECT_DIR)  # runs/ and downloaded weights land next to this script, whatever folder you start from

    if args.info:
        print_info()
        return 0

    # ---- 1. dataset ----
    if args.data:
        data_yaml = Path(args.data).expanduser()
        if not data_yaml.is_absolute():
            data_yaml = PROJECT_DIR / data_yaml
        if data_yaml.is_dir():
            data_yaml = data_yaml / "data.yaml"
        if not data_yaml.exists():
            print(f"Could not find {data_yaml}\nGive the path to the data.yaml inside the unzipped dataset folder.")
            return 1
    else:
        data_yaml = download_dataset(args.workspace, args.project, args.rf_version, args.redownload)
    check_dataset(data_yaml)
    if args.check_only:
        return 0

    # ---- 2. settings and device ----
    epochs, imgsz, size, fraction = args.epochs, args.imgsz, args.model_size, 1.0
    if args.quick:
        epochs, imgsz, size, fraction = 1, 320, "n", 0.1
        print("\nQUICK TEST: 1 epoch, 320 px, nano model, 10% of the pictures. The model will be poor on purpose.")
    try:
        from ultralytics import YOLO
        device, description = pick_device(args.device)
    except ImportError:
        print("ultralytics or torch is not installed. Run:  pip install -r requirements.txt")
        return 1
    batch = args.batch
    if device == "cpu" and batch == -1:
        batch = 8  # automatic batch size only works on a GPU
    print(f"\nTraining on: {description}")
    print(f"Model yolo11{size}.pt | epochs {epochs} | image size {imgsz} | batch {batch} | patience {args.patience}")

    if device == "cpu" and not args.quick and not args.yes:
        print("\nNo GPU is available, so training on the CPU can be MANY times slower (hours instead of minutes).\n"
              "To make it faster: --model-size n --imgsz 416 --epochs 30, and try --quick first.")
        try:
            answer = input("Continue on the CPU anyway? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() != "y":
            print("Stopped. Nothing was trained.")
            return 0

    # ---- 3. train ----
    model = YOLO(f"yolo11{size}.pt")  # downloads the starting weights the first time
    started = time.time()
    train_args = dict(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch,
                      patience=args.patience, device=device, workers=args.workers, plots=True)
    if fraction != 1.0:
        train_args["fraction"] = fraction
    try:
        results = model.train(**train_args)
    except KeyboardInterrupt:
        trainer = getattr(model, "trainer", None)
        where = f"{trainer.save_dir}/weights/last.pt" if trainer is not None else "runs/detect/<your run>/weights/last.pt"
        print(f"\nTraining stopped by you. To continue later run:\n  yolo train resume model={where}")
        return 1
    save_dir = Path(getattr(results, "save_dir", None) or model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    print(f"\nTraining finished in {(time.time() - started) / 60:.1f} minutes.")
    print(f"Results folder: {save_dir}")
    if not best_pt.exists():
        print("best.pt was not created. Look at the messages above for the reason.")
        return 1

    # ---- 4. validate ----
    best = YOLO(str(best_pt))
    metrics = best.val(data=str(data_yaml), plots=False, verbose=False, device=device)
    print(f"\nmAP50: {metrics.box.map50:.3f}    mAP50-95: {metrics.box.map:.3f}")
    for i, n in metrics.names.items():
        print(f"  {n:14} mAP50-95 = {metrics.box.maps[i]:.3f}")
    print_threshold_table(metrics)

    # ---- 5. example predictions ----
    if not args.no_predict and not args.quick:
        root = data_yaml.parent
        folder = next((root / s / "images" for s in ("test", "valid", "val") if (root / s / "images").exists()), None)
        images = sorted(p for p in folder.iterdir() if p.is_file())[:12] if folder else []
        if images:
            out = best.predict(source=[str(p) for p in images], conf=0.40, save=True, verbose=False)
            print(f"\nExample predictions saved to: {Path(out[0].save_dir)}  (open the pictures and look for mistakes)")

    # ---- 6. hand over to live_detect.py ----
    if args.quick:
        print("\nQuick test finished: the whole pipeline works. best.pt was NOT replaced. "
              "Now run  python train_local.py  for the real training.")
        return 0
    archive_old_best()
    shutil.copy2(best_pt, PROJECT_DIR / "best.pt")
    print(f"\nYour model is ready: {PROJECT_DIR / 'best.pt'}")
    print("Next:  python live_detect.py        (built-in camera)")
    return 0


if __name__ == "__main__":  # this guard is required on Windows when training uses worker processes
    sys.exit(main())
