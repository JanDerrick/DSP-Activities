"""
Live handgun / knife / bag detection with a YOLO11 model
========================================================
Runs the model you trained in the notebook (best.pt) on a camera, a phone camera,
an IP camera or a video file. It draws boxes, shows counts, and raises an alert
(red banner, beep, saved snapshot, log line) when a weapon class is seen in
several frames in a row.

=====================  QUICK START  =====================
1. pip install -r requirements.txt
2. Put best.pt (downloaded from Colab) in the same folder as this script,
   or pass its location with --model.
3. Run it:

   python live_detect.py                          built-in laptop camera
   python live_detect.py --list-cameras           show which camera numbers work
   python live_detect.py --source 1               2nd camera: USB webcam, DroidCam, Iriun...
   python live_detect.py --source http://192.168.1.50:8080/video      phone (IP Webcam app)
   python live_detect.py --source rtsp://user:pass@192.168.1.60:554/stream1   IP / CCTV camera
   python live_detect.py --source test_clip.mp4   a video file (best way to test safely)

Keys in the video window:
   q or Esc = quit    s = save snapshot    p = pause    + / - = raise / lower confidence

Search this file for ">>> CHANGE" to find the settings you may want to edit.
Every setting can also be given on the command line (see:  python live_detect.py --help).
"""

import argparse
import csv
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # hide noisy warnings while probing cameras

import cv2

try:  # works on OpenCV 4.x and 5.x; the script prints its own helpful messages instead
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass

# =====================================================================
# SETTINGS
# =====================================================================

# >>> CHANGE: path to your trained weights.
MODEL_PATH = "best.pt"

# >>> CHANGE: which camera / stream / file to use.
#     0 = built-in laptop camera, 1 = next camera, "http://..." = phone or IP camera,
#     "clip.mp4" = a video file.  See the guide for phone and webcam setup.
SOURCE = "0"

# >>> CHANGE: how sure the model must be before a box is shown (0 to 1).
#     Weapons get their own threshold so you can make them more sensitive.
CONF = 0.50          # bags and other objects
WEAPON_CONF = 0.40   # handgun / knife (lower = catches more, but more false alarms)

IMGSZ = 640          # image size given to the model. 480 or 320 is faster on a slow laptop.
CONFIRM_FRAMES = 3   # a weapon must be seen in this many checks in a row before the alert fires
ALERT_COOLDOWN = 10  # seconds to wait between alerts (stops beeping and saving every frame)
SKIP = 1             # run the model on every Nth frame. 2 or 3 gives a big speed-up on slow laptops.
SAVE_DIR = "detections"  # snapshots and log.csv go here

# >>> CHANGE: a class counts as a WEAPON if its name contains one of these words.
#     Check the class names printed at start-up and add yours if they are different.
WEAPON_WORDS = ("gun", "pistol", "firearm", "revolver", "knife", "knives", "blade", "weapon")

HEADLESS_HINT = ("This OpenCV build cannot open windows (a 'headless' build is probably installed).\n"
                 "  Fix:  pip uninstall -y opencv-python-headless opencv-python   then   pip install opencv-python\n"
                 "Continuing without a window.")

LIVE_PREFIXES = ("http://", "https://", "rtsp://", "rtmp://", "udp://", "tcp://")
RED = (0, 0, 255)          # BGR colours
BLUE = (255, 144, 30)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


# =====================================================================
# CAMERA HANDLING
# =====================================================================

def parse_source(text: str):
    """'0' -> 0 (camera number). Anything else stays text: a URL or a file path."""
    text = str(text).strip()
    return int(text) if text.isdigit() else text


def is_live(source) -> bool:
    return isinstance(source, int) or str(source).lower().startswith(LIVE_PREFIXES)


def open_capture(source, width: int = 0, height: int = 0):
    """Open a camera, stream or file. On Windows, camera numbers are tried with the
    DirectShow backend first because it is faster and more reliable."""
    if isinstance(source, int) and os.name == "nt":
        cap = None
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
            cap = cv2.VideoCapture(source, backend)
            if cap.isOpened():
                break
            cap.release()
    else:
        cap = cv2.VideoCapture(source)
    if cap.isOpened():
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep the delay low (some drivers ignore this)
    return cap


class LatestFrame:
    """Reads a live camera in a background thread and always hands over the NEWEST frame.
    Without this, phone and network streams build up a queue and the picture lags behind."""

    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame, self.seq, self.seen = None, 0, 0
        self.alive = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        failures = 0
        while self.alive:
            ok, frame = self.cap.read()
            if not ok:
                failures += 1
                if failures > 100:  # about two seconds without a frame: the stream is gone
                    self.alive = False
                    break
                time.sleep(0.02)
                continue
            failures = 0
            with self.lock:
                self.frame, self.seq = frame, self.seq + 1

    def read(self, timeout: float = 3.0):
        start = time.time()
        while self.alive and time.time() - start < timeout:
            with self.lock:
                if self.seq != self.seen:
                    self.seen = self.seq
                    return True, self.frame.copy()
            time.sleep(0.003)
        return False, None

    def release(self):
        self.alive = False
        self.thread.join(timeout=1)
        self.cap.release()


class FileFrames:
    """Reads a video file frame by frame, in order (no skipping)."""

    def __init__(self, cap):
        self.cap = cap

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()


def list_cameras(max_index: int = 6) -> None:
    print("Looking for cameras (this can take a few seconds)...")
    found = 0
    for i in range(max_index):
        cap = open_capture(i)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok:
                h, w = frame.shape[:2]
                print(f"  --source {i}   works  ({w}x{h})")
                found += 1
        cap.release()
    if not found:
        print("  No camera found. Close apps that use the camera (Zoom, Teams, Camera app) and "
              "check Settings > Privacy & security > Camera.")
    else:
        print("The built-in laptop camera is usually 0. A phone app such as DroidCam or Iriun "
              "appears as the next number.")


def find_latest_weights():
    """Newest runs/**/weights/best.pt next to this script (created by train_local.py)."""
    here = Path(__file__).resolve().parent
    found = sorted(here.glob("runs/**/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def open_failure_hint(source) -> str:
    if isinstance(source, int):
        return (f"Camera {source} could not be opened.\n"
                "  - Close other apps that use the camera (Zoom, Teams, browser tabs, Camera app).\n"
                "  - Windows: Settings > Privacy & security > Camera > allow apps and desktop apps.\n"
                "  - Run  python live_detect.py --list-cameras  and try another number.")
    if str(source).lower().startswith(LIVE_PREFIXES):
        return (f"Could not open the stream {source}\n"
                "  - Phone and laptop must be on the SAME Wi-Fi network.\n"
                "  - Keep the phone app open and the stream started.\n"
                "  - Open the same address in your laptop's web browser to check it works.\n"
                "  - IP Webcam addresses end with /video. DroidCam uses port 4747.")
    return f"Could not open the video file {source}. Check the path and the file type."


# =====================================================================
# DETECTION AND DRAWING
# =====================================================================

def is_weapon(name: str, words) -> bool:
    return any(w in name.lower() for w in words)


def detect(model, frame, args, conf, weapon_conf, weapon_ids):
    """Run the model on one frame. Returns a list of (x1, y1, x2, y2, confidence, class_id)."""
    kwargs = {"imgsz": args.imgsz, "conf": min(conf, weapon_conf), "verbose": False}
    if args.device:
        kwargs["device"] = args.device
    if args.half:
        kwargs["half"] = True
    result = model.predict(frame, **kwargs)[0]
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    kept = []
    for (x1, y1, x2, y2), c, k in zip(xyxy, confs, classes):
        needed = weapon_conf if int(k) in weapon_ids else conf
        if c >= needed:
            kept.append((int(x1), int(y1), int(x2), int(y2), float(c), int(k)))
    return kept


def put_label(img, text, x, y, color):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    top = max(y - th - base - 4, 0)
    cv2.rectangle(img, (x, top), (x + tw + 6, top + th + base + 4), color, -1)
    cv2.putText(img, text, (x + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)


def draw(frame, dets, names, weapon_ids, fps, conf, weapon_conf, alert):
    """Draw boxes, the status panel and (when alerting) the red banner. Returns the frame."""
    for x1, y1, x2, y2, c, k in dets:
        weapon = k in weapon_ids
        color = RED if weapon else BLUE
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if weapon else 2)
        put_label(frame, f"{names[k]} {c:.2f}", x1, y1, color)

    counts = {k: 0 for k in names}
    for *_, k in dets:
        counts[k] += 1
    lines = [f"FPS {fps:4.1f}   conf {conf:.2f} / weapon {weapon_conf:.2f}   (+/- to change)",
             "   ".join(f"{names[k]}: {counts[k]}" for k in names)]
    panel_h = 22 * len(lines) + 8
    cv2.rectangle(frame, (0, frame.shape[0] - panel_h), (frame.shape[1], frame.shape[0]), BLACK, -1)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (8, frame.shape[0] - panel_h + 22 * (i + 1) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)

    if alert:
        found = sorted({names[k] for *_, k in dets if k in weapon_ids})
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), RED, 8)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 38), RED, -1)
        cv2.putText(frame, "WEAPON DETECTED: " + ", ".join(found), (12, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, WHITE, 2, cv2.LINE_AA)
    return frame


# =====================================================================
# ALERTS
# =====================================================================

def play_beep() -> None:
    try:
        import winsound  # Windows only
        winsound.Beep(1000, 250)
        winsound.Beep(1400, 250)
    except ImportError:
        print("\a", end="", flush=True)  # terminal bell on macOS / Linux


def raise_alert(frame, dets, names, weapon_ids, args) -> None:
    found = sorted({names[k] for *_, k in dets if k in weapon_ids})
    top = max(c for *_, c, k in dets if k in weapon_ids)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = ""
    if not args.no_save:
        folder = Path(args.save_dir)
        folder.mkdir(parents=True, exist_ok=True)
        label = "-".join(found).replace(" ", "_")
        path = str(folder / f"{stamp}_{label}.jpg")
        cv2.imwrite(path, frame)
        log = folder / "log.csv"
        new = not log.exists()
        with log.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["time", "classes", "top_confidence", "snapshot"])
            writer.writerow([datetime.now().isoformat(timespec="seconds"), ";".join(found),
                             f"{top:.2f}", path])
    if not args.no_beep:
        threading.Thread(target=play_beep, daemon=True).start()
    print(f"[{stamp}] ALERT: {', '.join(found)} (confidence {top:.2f})" + (f" -> {path}" if path else ""))


# =====================================================================
# MAIN
# =====================================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Live handgun / knife / bag detection with a YOLO11 model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", default=MODEL_PATH, help="path to the trained weights (best.pt)")
    p.add_argument("--source", default=SOURCE,
                   help="camera number (0, 1, ...), a stream URL (http://, rtsp://) or a video file")
    p.add_argument("--conf", type=float, default=CONF, help="confidence needed for bags / other objects")
    p.add_argument("--weapon-conf", type=float, default=WEAPON_CONF, help="confidence needed for weapons")
    p.add_argument("--imgsz", type=int, default=IMGSZ, help="model input size (smaller = faster)")
    p.add_argument("--confirm-frames", type=int, default=CONFIRM_FRAMES,
                   help="checks in a row with a weapon before the alert fires")
    p.add_argument("--cooldown", type=float, default=ALERT_COOLDOWN, help="seconds between alerts")
    p.add_argument("--skip", type=int, default=SKIP, help="run the model on every Nth frame")
    p.add_argument("--weapon-words", default=",".join(WEAPON_WORDS),
                   help="comma-separated words that mark a class as a weapon")
    p.add_argument("--device", default="", help="cpu, 0 (first NVIDIA GPU), mps... (empty = automatic)")
    p.add_argument("--half", action="store_true", help="use half precision (NVIDIA GPU only)")
    p.add_argument("--width", type=int, default=0, help="ask the camera for this width (0 = default)")
    p.add_argument("--height", type=int, default=0, help="ask the camera for this height (0 = default)")
    p.add_argument("--save-dir", default=SAVE_DIR, help="folder for snapshots and log.csv")
    p.add_argument("--no-save", action="store_true", help="do not save snapshots or the log")
    p.add_argument("--no-beep", action="store_true", help="no sound on alerts")
    p.add_argument("--no-window", action="store_true", help="do not open a video window (headless)")
    p.add_argument("--output", default="", help="also record the annotated video to this .mp4 file")
    p.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = never)")
    p.add_argument("--list-cameras", action="store_true", help="show which camera numbers work, then exit")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list_cameras:
        list_cameras()
        return 0

    source = parse_source(args.source)
    words = tuple(w.strip().lower() for w in args.weapon_words.split(",") if w.strip())

    if not Path(args.model).exists() and args.model == MODEL_PATH:
        newest = find_latest_weights()
        if newest:
            print(f"best.pt was not found here, using the newest trained model instead: {newest}")
            args.model = str(newest)
    if not Path(args.model).exists():
        print(f"Model file not found: {args.model}\n"
              "Download best.pt from the training notebook and put it next to this script, "
              "or use --model path\\to\\best.pt")
        return 1
    try:
        from ultralytics import YOLO
    except ImportError:
        print("The ultralytics package is missing. Run:  pip install -r requirements.txt")
        return 1

    model = YOLO(args.model)
    names = dict(model.names)
    weapon_ids = {k for k, n in names.items() if is_weapon(n, words)}
    print("Model classes:", ", ".join(f"{k}={n}" for k, n in names.items()))
    print("Weapon classes:", ", ".join(names[k] for k in sorted(weapon_ids)) or "NONE")
    if not weapon_ids:
        print("WARNING: no class name matches --weapon-words, so no alert will ever fire.\n"
              "         Add your class names to WEAPON_WORDS at the top of this file.")

    cap = open_capture(source, args.width, args.height)
    if not cap.isOpened():
        print(open_failure_hint(source))
        return 1
    reader = LatestFrame(cap) if is_live(source) else FileFrames(cap)
    if is_live(source):
        for _ in range(3):  # let the camera auto-adjust exposure
            reader.read()

    show = not args.no_window
    window = "YOLO11 detection  (q = quit)"
    if show:
        try:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        except cv2.error:
            print(HEADLESS_HINT)
            show = False

    writer = None
    fps, last_alert, streak, frame_no = 0.0, 0.0, 0, 0
    conf, weapon_conf = args.conf, args.weapon_conf
    dets = []
    print("Running. Press q in the video window (or Ctrl+C here) to stop.")
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                print("The camera, stream or video has ended.")
                break
            started = time.time()

            if frame_no % max(args.skip, 1) == 0:
                dets = detect(model, frame, args, conf, weapon_conf, weapon_ids)
                streak = streak + 1 if any(d[5] in weapon_ids for d in dets) else 0
            frame_no += 1

            alert = streak >= args.confirm_frames
            draw(frame, dets, names, weapon_ids, fps, conf, weapon_conf, alert)
            if alert and time.time() - last_alert >= args.cooldown:
                last_alert = time.time()
                raise_alert(frame, dets, names, weapon_ids, args)

            if args.output:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
                writer.write(frame)

            if show:
                try:
                    cv2.imshow(window, frame)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error:
                    print(HEADLESS_HINT)
                    show, key = False, 255
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
                    snap = Path(args.save_dir) / f"snapshot_{datetime.now():%Y-%m-%d_%H-%M-%S}.jpg"
                    cv2.imwrite(str(snap), frame)
                    print("Saved", snap)
                elif key in (ord("+"), ord("=")):
                    conf, weapon_conf = min(conf + 0.05, 0.95), min(weapon_conf + 0.05, 0.95)
                elif key == ord("-"):
                    conf, weapon_conf = max(conf - 0.05, 0.05), max(weapon_conf - 0.05, 0.05)
                elif key == ord("p"):
                    print("Paused. Press p to continue.")
                    while True:
                        k = cv2.waitKey(100) & 0xFF
                        if k in (ord("p"), ord("q"), 27):
                            break
                    if k in (ord("q"), 27):
                        break

            if args.max_frames and frame_no >= args.max_frames:
                break
            elapsed = max(time.time() - started, 1e-3)
            fps = 1.0 / elapsed if fps == 0 else 0.9 * fps + 0.1 / elapsed
    except KeyboardInterrupt:
        pass
    finally:
        reader.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    print("Stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
