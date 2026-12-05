# YOLO11 Handgun, Knife and Bag Detection: VS Code version

Everything here runs on your own computer: it trains a YOLO11 model on your Roboflow dataset, then runs it live on your laptop camera, a phone, a webcam or a video file.

**Responsible use.** A detector like this makes mistakes (false alarms and misses). Use it as a helper to a person, never as the only safety measure. Only record places and people you have permission to record, and test with photos or video clips, not realistic props around people.

## What is in this folder

| File | What it is |
|---|---|
| `train_local.py` | Downloads your Roboflow dataset, checks it, trains YOLO11, and saves `best.pt` here |
| `live_detect.py` | Runs `best.pt` on a camera, stream or video file and raises alerts |
| `requirements.txt` | The Python packages to install |
| `.env.example` | Template for your Roboflow API key (copy it to `.env`) |
| `.vscode/launch.json` | One-click run options for VS Code (press F5) |
| `.gitignore` | Keeps your key, datasets and models out of Git |

Preparing the dataset in Roboflow (classes, labeling, versions) is explained in the main setup guide, Part A. This README covers everything that happens on your computer.

---

## 1. One-time setup

1. **Install Python 3.10, 3.11 or 3.12** from python.org. On the first screen tick **Add python.exe to PATH**.
2. **Install VS Code** and, when it suggests it, the **Python** extension.
3. In VS Code choose **File > Open Folder** and open this folder.
4. Open a terminal: **Terminal > New Terminal** (or Ctrl+`).
5. Create and activate a virtual environment:

   ```
   python -m venv venv
   venv\Scripts\activate
   ```

   - VS Code may ask whether to use the new environment. Click **Yes**. If not, press Ctrl+Shift+P, choose **Python: Select Interpreter**, and pick `.\venv\Scripts\python.exe`.
   - If PowerShell says *running scripts is disabled*, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, or open a **Command Prompt** terminal instead (the arrow next to the + in the terminal panel).
6. **NVIDIA GPU only:** training is far faster on one. Run `nvidia-smi` in the terminal. If it shows your GPU, install the CUDA build of PyTorch *before* step 7: open pytorch.org/get-started/locally, choose Stable, Windows, Pip, Python and a CUDA version, and run the command it shows. No NVIDIA GPU? Skip this step.
7. Install the packages:

   ```
   pip install -r requirements.txt
   ```
8. **Make sure the camera window works.** The Roboflow package installs a "headless" OpenCV that cannot open windows. Fix it once with these three commands:

   ```
   pip uninstall -y opencv-python-headless opencv-python
   pip install opencv-python
   ```
9. Check everything:

   ```
   python train_local.py --info
   ```

   It lists your Python, the packages, whether PyTorch sees your GPU, and whether a Roboflow key was found.

---

## 2. Get your dataset

Prepare and version your dataset in Roboflow first (the main guide, Part A). Then choose one way to get it onto your computer.

**Option A: automatic download with your API key**

1. Copy `.env.example` to a new file named `.env`.
2. Open `.env` and replace the text after `=` with your **private** Roboflow API key.
3. At the top of `train_local.py` set `RF_WORKSPACE`, `RF_PROJECT` and `RF_VERSION`. Copy them from **Show download code** on your dataset version page.

**Option B: download the ZIP yourself (no key needed)**

1. In Roboflow open your dataset version, choose **Download Dataset**, format **YOLOv11**, and download the ZIP to your computer.
2. Unzip it into a new folder, for example `datasets\my_dataset`. It must contain `data.yaml`, `train` and `valid` folders.
3. Train with `--data datasets\my_dataset\data.yaml` (see the next section).

---

## 3. Train

**Run a quick test first.** It takes a few minutes and proves that your whole setup works. It uses tiny settings, so the model it makes is poor on purpose, and it never replaces your real `best.pt`.

- VS Code: open **Run and Debug** (Ctrl+Shift+D), pick **2. Train: quick test**, and press the green play button (or F5).
- Or in the terminal: `python train_local.py --quick`

**Then the real training:**

- VS Code: **3. Train: real training (Roboflow download)**, or **3b** if you downloaded the ZIP yourself.
- Or in the terminal: `python train_local.py` (or `python train_local.py --data datasets\my_dataset\data.yaml`)

**What you will see**

1. The dataset check: classes, images per split, and labeled objects per class. Read the warnings. A class that is `MISSING` or has few examples gives a weak model.
2. The device it will train on (your GPU or the CPU).
3. Training progress, one line per epoch.
4. Accuracy (mAP50) and a table of precision and recall per class at several confidence thresholds. Use it to choose `--weapon-conf` and `--conf` for live detection.
5. A few example predictions saved in the results folder. Open them and look for mistakes.
6. `Your model is ready: ...\best.pt`. An older `best.pt` is kept as `best_<date>.pt`.

**How long does it take?**

| Computer | What to expect |
|---|---|
| NVIDIA GPU | From about 20 minutes to a couple of hours, depending on the dataset size and the GPU |
| CPU only | Many times slower (hours or more). The script warns you and asks before it starts. |

**CPU-only tips:** use `--model-size n --imgsz 416 --epochs 30`, keep the dataset small, and run the quick test first. If you start it and then change your mind, press Ctrl+C.

**Useful options** (all of them also exist as settings at the top of `train_local.py`)

| Option | Meaning |
|---|---|
| `--model-size n` / `s` / `m` | Smaller is faster, larger is more accurate. Default `s`. |
| `--epochs 100` | More training rounds (it stops early when there is no improvement) |
| `--imgsz 640` | Image size. Keep it equal to the size you resized to in Roboflow. |
| `--batch 8` | Pictures per step. Default -1 picks the best size for your GPU. |
| `--workers 0` | Use if Windows shows a "paging file" or worker error |
| `--device cpu` | Force the CPU |
| `--check-only` | Download and check the dataset, then stop |
| `--redownload` | Download the dataset again |
| `--yes` | Do not ask before training on the CPU |

**If training is interrupted** (computer went to sleep, Ctrl+C), continue with:

```
yolo train resume model=runs\detect\train\weights\last.pt
```

---

## 4. Run live detection

Put `best.pt` in this folder (training does that for you). If it is missing, `live_detect.py` uses the newest model it finds under `runs\`.

- VS Code: **4. Live: built-in laptop camera** and press F5.
- Or in the terminal: `python live_detect.py`

**Choose the camera with `--source`.** In VS Code use options 4b to 4e. They ask you for the camera number, the address or the file.

| Camera | Terminal command |
|---|---|
| Built-in laptop camera | `python live_detect.py` |
| List the cameras that work | `python live_detect.py --list-cameras` |
| USB webcam, DroidCam, Iriun, Camo | `python live_detect.py --source 1` (try 2, 3) |
| Android phone, IP Webcam app | `python live_detect.py --source http://192.168.1.50:8080/video` |
| IP or CCTV camera | `python live_detect.py --source "rtsp://user:pass@192.168.1.60:554/stream1"` |
| Video file | `python live_detect.py --source clip.mp4` |

For a phone over Wi-Fi, both devices must be on the same network, and the address must end with `/video` for the IP Webcam app. Test the address in your laptop's web browser first.

**What you see.** Red boxes are weapons and blue boxes are everything else. The bottom panel shows FPS, thresholds and counts. A red banner and border appear when a weapon is seen in several checks in a row. On an alert it also beeps (Windows), saves a snapshot in `detections\`, and adds a line to `detections\log.csv`.

**Keys in the video window:** `q` or Esc quits, `s` saves a snapshot, `p` pauses, `+` and `-` change the confidence thresholds while it runs.

**Common tuning options**

| I want to... | Option |
|---|---|
| Catch more weapons (more false alarms) | `--weapon-conf 0.30` |
| Fewer false alarms | `--weapon-conf 0.55 --confirm-frames 5` |
| Run faster on a slow laptop | `--skip 2 --imgsz 480 --width 640 --height 480` |
| Use an NVIDIA GPU | `--device 0` |
| Record the result | `--output result.mp4` |
| No sound or no saved files | `--no-beep` or `--no-save` |
| Treat another class as a weapon | `--weapon-words gun,knife,scissors` |

All options: `python live_detect.py --help`.

---

## 5. How the VS Code run options work

Open **Run and Debug** (Ctrl+Shift+D). The drop-down at the top lists the options from `.vscode/launch.json`. Pick one and press the green play button or F5. The program runs in the terminal panel at the bottom. Stop it with `q` in the video window, Ctrl+C in the terminal, or the red square in the debug toolbar.

| Option | What it runs |
|---|---|
| 1. Check my setup | `train_local.py --info` |
| 2. Train: quick test | `train_local.py --quick` |
| 3. Train: real training | `train_local.py` |
| 3b. Train: dataset I already downloaded | `train_local.py --data <asks you>` |
| 4. Live: built-in laptop camera | `live_detect.py` |
| 4b. Live: list my cameras | `live_detect.py --list-cameras` |
| 4c. Live: another camera number | `live_detect.py --source <asks you>` |
| 4d. Live: phone or IP camera address | `live_detect.py --source <asks you>` |
| 4e. Live: video file | `live_detect.py --source <asks you>` |

To add your own option (for example your phone's address with your favorite settings), copy one block in `launch.json` and change its `name` and `args`.

---

## 6. Your folder after running

```
yolo11_weapon_detection_vscode\
  train_local.py
  live_detect.py
  requirements.txt
  README.md
  .env                  your Roboflow key (you create it, never share it)
  best.pt               your trained model
  best_<date>.pt        older models, kept automatically
  datasets\             downloaded datasets
  runs\detect\train\    training results: charts, confusion matrix, weights
  detections\           alert snapshots and log.csv
  venv\                 your Python environment
```

---

## 7. Troubleshooting

| Problem | What to try |
|---|---|
| `python` is not recognized | Reinstall Python and tick **Add python.exe to PATH**, then reopen VS Code |
| `Activate.ps1 cannot be loaded` | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, or use a Command Prompt terminal |
| VS Code runs the wrong Python | Ctrl+Shift+P, **Python: Select Interpreter**, choose `.\venv\Scripts\python.exe` |
| `ModuleNotFoundError: ultralytics` | The virtual environment is not active, or step 7 was skipped. Activate it and run `pip install -r requirements.txt`. |
| `--info` says no GPU, but you have an NVIDIA one | You installed the CPU build of PyTorch. Do step 6, then `pip install --force-reinstall torch torchvision` with the command from pytorch.org. |
| `CUDA out of memory` | Use `--batch 4` (or the default -1), `--imgsz 512`, or `--model-size n` |
| "The paging file is too small" or worker errors | Add `--workers 0` |
| `Roboflow download failed` | Check the **private** key in `.env`, the three IDs from *Show download code*, the version number and your internet. Or use Option B (ZIP). |
| A class shows `MISSING` in the dataset check | The class names do not match. Use **Modify Classes** in Roboflow and generate a new version. |
| The video window does not open and a "headless" message appears | Run the three commands in step 8 |
| The camera will not open or is black | Close Zoom, Teams, the Camera app and browser tabs that use it. In Windows: Settings > Privacy & security > Camera > allow desktop apps. |
| The wrong camera opens | Run option 4b and try the other numbers |
| The phone stream will not open | Same Wi-Fi, app running, `/video` at the end, firewall allowing Python. Test the address in a browser first. |
| No alert although a weapon is visible | Look at the start-up line `Weapon classes:`. If it says NONE, set `--weapon-words`. Otherwise lower `--weapon-conf`. |
| Too many false alarms | Raise `--weapon-conf` and `--confirm-frames`, then add background images in Roboflow and retrain |

---

## 8. Improve the model over time

The most effective way to cut false alarms and misses:

1. Keep the snapshots from `detections\` and any frames you save with `s`.
2. Upload the frames that were wrong to Roboflow and label them correctly. A frame with a false alarm and no real object becomes a background image.
3. Generate a new dataset version and set `RF_VERSION` to it (or download the new ZIP).
4. Run `python train_local.py` again, then use the new `best.pt`.
