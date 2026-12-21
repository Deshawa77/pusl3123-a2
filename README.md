# PUSL3123 Assessment 2 - Facial Expression Recognition (FER2013)

CNN-based facial expression classifier trained on FER2013 (48x48 greyscale, 7 classes) with a real-time webcam application.

## Project layout
```
PUSL3123_A2/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── Task1_Baseline_CNN.ipynb      data pipeline + baseline CNN (run on Google Colab, T4 GPU)
│   ├── Task2_Ablation_Study.ipynb    ablation study, stacking, final model selection (Colab, T4 GPU)
│   └── Task2b_Analysis.ipynb         bootstrap CIs, McNemar, calibration, Grad-CAM, robustness, leave-one-out (Colab)
├── src/
│   ├── realtime_fer.py               Task 3 real-time webcam application
│   └── analyze_sessions.py           pools the live session logs into report tables/figures
├── models/
│   └── final_model.pth               final CNN selected in Task 2 (weights + architecture config + normalisation stats)
└── results/                          figures, ablation_summary.csv, final_results.json, baseline_results.json
```
Python versions of the notebooks (File > Download > .py in Colab) are in `src/` for the source-code requirement.

## 1. Install (Python 3.10 - 3.12 recommended)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate        macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
CPU-only PyTorch is sufficient for the app (the model has ~1M parameters).

## 2. Check the setup (no camera needed)
```bash
python src/realtime_fer.py --selftest
```
Expected: `SELFTEST OK | model '...' | ... parameters ...`. If the Haar cascade is not bundled with your OpenCV
(OpenCV 5 builds), the script downloads the standard `haarcascade_frontalface_default.xml` once into `models/`.
You can also pass the DLE-provided file: `--cascade path/to/haarcascade_frontalface_default.xml`.

## 3. Run the real-time application
```bash
python src/realtime_fer.py                  # default webcam
python src/realtime_fer.py --source 1       # another camera
python src/realtime_fer.py --source clip.mp4 --out annotated.mp4 --no-display   # offline on a video file
```
On-screen: face box, predicted expression with confidence, probability bars for the main face, FPS, and a reminder that the
output is a classification of a *visible expression*, not of a person's emotional state.

| Key | Action |
|---|---|
| `q` / `Esc` | quit (saves the session log) |
| `Space` | pause / resume |
| `s` | save screenshot into the session folder |
| `1`-`7` | declare the expression being performed (angry, disgust, fear, happy, neutral, sad, surprise); frames are then logged against it |
| `0` | clear the declared expression |
| `b` / `t` / `h` | toggle probability bars / temporal smoothing / help text |

Useful options: `--smooth 1.0` (no smoothing), `--min-conf 0.5` (grey out low-confidence labels), `--min-neighbors`, `--min-face`,
`--margin`, `--clahe`, `--tta on|off`, `--no-mirror`. Run `python src/realtime_fer.py -h` for all of them.

Every run writes `session_logs/<timestamp>/` containing `predictions.csv`, `session_summary.json` and, if expressions were
declared with keys 1-7, `live_confusion.csv` / `live_confusion.png` (a live-webcam confusion matrix used in the report).

## 3b. Latency benchmark and live-session analysis
```bash
python src/realtime_fer.py --benchmark --max-frames 200          # per-stage latency (detect / preprocess / CNN / draw) on this machine
python src/analyze_sessions.py --logs session_logs --test-results results/final_results.json --out results/live_analysis
```
`analyze_sessions.py` accepts an optional `--meta session_meta.csv` (columns `session,person,condition`) for per-person and per-condition tables.
If `final_model_calibrated.pth` (from Task2b) is used, the app reads the stored softmax temperature automatically (`--model models/final_model_calibrated.pth`).

## 4. Reproducing the training (Google Colab)
1. Upload `W2_Dataset-*.zip` to Google Drive (`MyDrive/PUSL3123/`). Do not unzip it.
2. Run `Task1_Baseline_CNN.ipynb` (T4 GPU), then `Task2_Ablation_Study.ipynb`, then `Task2b_Analysis.ipynb`. Both read/write `MyDrive/PUSL3123/`.
3. Task 2 produces `final_model.pth`; copy it to `models/`.
Seeds are fixed (42, 43, 44); the validation split (`split_indices.json`) is created once in Task 1 and reused by Task 2.
The FER2013 test folder is only used for the final reported evaluation.

## 5. Troubleshooting
* *Camera does not open*: close other apps using it; try `--source 1`; on macOS allow camera access for Terminal/IDE; on Linux check `/dev/video0` permissions.
* *No face detected*: face the camera, add front lighting, remove obstructions, move closer (`--min-face 60`) or relax `--min-neighbors 4`.
* *Model not found*: copy `final_model.pth` into `models/` or pass `--model path`.

## 6. Generative AI
Use of generative AI is declared in the signed Generative AI Declaration appendix of the report.
