#!/usr/bin/env python3
"""
PUSL3123 AI and Machine Learning - Assessment 2, Task 3
Real-time facial expression recognition from a webcam (or a video / image file).

Pipeline (one pass per frame)
    webcam frame -> mirror -> greyscale -> Haar-cascade face detection -> crop (+ small margin)
    -> resize 48x48 -> normalise with the TRAINING-set mean/std -> CNN (optionally + horizontal-flip TTA)
    -> softmax probabilities -> temporal smoothing per tracked face -> on-screen label, confidence and probability bars

The CNN is the final model selected in Task 2 (models/final_model.pth). The checkpoint stores the architecture
config, weights, normalisation statistics, class names and the TTA decision, so this script needs no other files.

IMPORTANT: predictions are classifications of VISIBLE FACIAL EXPRESSIONS, not assessments of a person's emotional state.

Interactive keys
    q / ESC quit            SPACE pause/resume        s save screenshot
    1..7    declare the expression you are PERFORMING (1 angry 2 disgust 3 fear 4 happy 5 neutral 6 sad 7 surprise)
            -> every frame is then logged against that intended label, which produces a live confusion matrix
    0       clear the intended label    b toggle probability bars    t toggle temporal smoothing    h toggle help

Examples
    python realtime_fer.py --selftest                     # check model + detector load, no camera needed
    python realtime_fer.py                                # default webcam (index 0)
    python realtime_fer.py --source 1                     # second camera
    python realtime_fer.py --source clip.mp4 --out annotated.mp4 --no-display
    python realtime_fer.py --source face.jpg
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

CLASSES_DEFAULT = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
COLORS = {  # BGR
    "angry": (50, 50, 220), "disgust": (50, 170, 80), "fear": (190, 90, 150), "happy": (40, 200, 240),
    "neutral": (185, 185, 185), "sad": (220, 120, 40), "surprise": (60, 150, 250)}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DISCLAIMER = "Predicts the visible facial expression only - not the person's true emotional state"


# --------------------------------------------------------------------------------------------- model
class Predictor:
    """Loads the Task 2 checkpoint and maps a list of 48x48 uint8 face crops to class probabilities."""

    def __init__(self, ckpt_path, device=None, tta="auto", temperature=None):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        self.torch, self.F = torch, F
        if not os.path.exists(ckpt_path):
            sys.exit(f"Model file not found: {ckpt_path}\n(copy final_model.pth from Drive task2_outputs into models/)")
        ck = torch.load(ckpt_path, map_location="cpu")
        self.cfg = ck["cfg"]
        self.classes = ck.get("classes", CLASSES_DEFAULT)
        self.mean, self.std = float(ck["mean"]), float(ck["std"])
        self.name = ck.get("name", "model")
        # temperature scaling fitted on validation data (Task 2b notebook); 1.0 = uncalibrated softmax
        self.temp = float(temperature if temperature is not None else ck.get("temperature", 1.0))
        self.tta = bool(ck.get("use_tta", False)) if tta == "auto" else (tta == "on")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = self._build(nn, self.cfg).to(self.device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    @staticmethod
    def _build(nn, cfg):
        # Must mirror FERNet from the Task 2 notebook exactly, otherwise the state_dict keys will not match.
        bn, ch, layers, in_c = cfg["bn"], list(cfg["channels"]), [], 1
        for c in ch:
            layers += [nn.Conv2d(in_c, c, 3, padding=1, bias=not bn)]
            if bn:
                layers.append(nn.BatchNorm2d(c))
            layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            if cfg["p_conv"] > 0:
                layers.append(nn.Dropout(cfg["p_conv"]))
            in_c = c

        class FERNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(*layers)
                head = [nn.Flatten(), nn.Linear(ch[-1] * 6 * 6, 256)]
                if bn:
                    head.append(nn.BatchNorm1d(256))
                head.append(nn.ReLU(inplace=True))
                if cfg["p_fc"] > 0:
                    head.append(nn.Dropout(cfg["p_fc"]))
                head.append(nn.Linear(256, 7))
                self.classifier = nn.Sequential(*head)

            def forward(self, x):
                return self.classifier(self.features(x))

        return FERNet()

    def predict(self, faces):
        """faces: list of 48x48 uint8 greyscale arrays -> ndarray [n, 7] of softmax probabilities."""
        torch, F = self.torch, self.F
        x = (np.stack(faces).astype(np.float32) / 255.0 - self.mean) / self.std
        t = torch.from_numpy(x).unsqueeze(1).to(self.device)
        with torch.no_grad():
            p = F.softmax(self.model(t) / self.temp, 1)
            if self.tta:
                p = (p + F.softmax(self.model(t.flip(3)) / self.temp, 1)) / 2
        return p.cpu().numpy()


# ----------------------------------------------------------------------------- detection / preprocessing
CASCADE_NAME = "haarcascade_frontalface_default.xml"
CASCADE_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/" + CASCADE_NAME


def find_cascade(path=None):
    """Locate the Haar cascade: explicit --cascade, OpenCV's bundled copy (opencv-python 4.x), next to this script or in
    ./models, otherwise download the standard OpenCV file once into ./models (OpenCV 5 wheels no longer bundle it)."""
    if path:
        if not os.path.isfile(path):
            sys.exit(f"--cascade file not found: {path}")
        return path
    here = os.path.dirname(os.path.abspath(__file__))
    cands = []
    bundled = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if bundled:
        cands.append(os.path.join(bundled, CASCADE_NAME))
    cands += [os.path.join(here, CASCADE_NAME), os.path.join(here, "models", CASCADE_NAME),
              os.path.join(os.getcwd(), CASCADE_NAME), os.path.join("models", CASCADE_NAME)]
    for c in cands:
        if os.path.isfile(c):
            return c
    dest = os.path.join("models", CASCADE_NAME)
    try:
        import urllib.request
        os.makedirs("models", exist_ok=True)
        print(f"Haar cascade not found locally - downloading it once to {dest} ...")
        urllib.request.urlretrieve(CASCADE_URL, dest)
        return dest
    except Exception as e:
        sys.exit(f"Could not find or download {CASCADE_NAME} ({e}).\nDownload it from the DLE page (or {CASCADE_URL}) "
                 "and pass it with --cascade path/to/file.xml")


def load_cascade(path=None):
    path = find_cascade(path)
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        sys.exit(f"Could not load the Haar cascade at {path}. Pass the DLE-provided file with --cascade.")
    return cascade


def detect_faces(cascade, gray, a):
    """Detect on a down-scaled, histogram-equalised copy for speed, return boxes (x,y,w,h) in full-frame pixels, largest first."""
    h, w = gray.shape
    s = a.det_width / w if w > a.det_width else 1.0
    small = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else gray
    small = cv2.equalizeHist(small)
    ms = max(20, int(a.min_face * s))
    found = cascade.detectMultiScale(small, scaleFactor=a.scale_factor, minNeighbors=a.min_neighbors, minSize=(ms, ms))
    boxes = [tuple(int(v / s) for v in b) for b in found]
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes[: a.max_faces]


def crop_face(gray, box, margin=0.05, clahe=None):
    """Crop the detected face (+ margin), resize to the 48x48 input the CNN was trained on."""
    x, y, w, h = box
    m = int(round(margin * max(w, h)))
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(gray.shape[1], x + w + m), min(gray.shape[0], y + h + m)
    face = cv2.resize(gray[y0:y1, x0:x1], (48, 48), interpolation=cv2.INTER_AREA)
    return clahe.apply(face) if clahe is not None else face


class FaceTracker:
    """Greedy nearest-centre tracker; keeps an exponential moving average of each face's probabilities so the
    displayed label does not flicker frame to frame. smooth = weight on the NEW frame (1.0 = no smoothing)."""

    def __init__(self, smooth=0.5, max_dist=0.75, ttl=8):
        self.smooth, self.max_dist, self.ttl = smooth, max_dist, ttl
        self.tracks, self.next_id = {}, 1

    def update(self, boxes, probs):
        for t in self.tracks.values():
            t["miss"] += 1
        out, used = [], set()
        for box, p in zip(boxes, probs):
            x, y, w, h = box
            c, size = np.array([x + w / 2.0, y + h / 2.0]), max(w, h)
            best, best_d = None, 1e18
            for tid, t in self.tracks.items():
                d = float(np.linalg.norm(c - t["c"]))
                if tid not in used and d < best_d and d < self.max_dist * max(size, t["size"]):
                    best, best_d = tid, d
            if best is None:
                best = self.next_id
                self.next_id += 1
                self.tracks[best] = dict(c=c, size=size, p=p.copy(), miss=0)
            else:
                t = self.tracks[best]
                t["p"] = self.smooth * p + (1.0 - self.smooth) * t["p"]
                t["c"], t["size"], t["miss"] = c, size, 0
            used.add(best)
            out.append((best, box, self.tracks[best]["p"].copy()))
        for tid in [k for k, t in self.tracks.items() if t["miss"] > self.ttl]:
            del self.tracks[tid]
        return out


# ------------------------------------------------------------------------------------------ session log
class Session:
    """Logs every primary-face prediction and builds a live confusion matrix for the frames where the performer
    declared which expression they were making (keys 1-7). This is the quantitative evidence for the report/video."""

    def __init__(self, classes, root, enabled=True):
        self.classes, self.enabled = classes, enabled
        self.dir = os.path.join(root, datetime.now().strftime("%Y%m%d_%H%M%S"))
        self.rows, self.t0 = [], time.time()
        self.conf = np.zeros((len(classes), len(classes)), dtype=int)  # rows: intended, cols: predicted
        self.intended_conf_sum = np.zeros(len(classes))
        self.pred_counts, self.shots = Counter(), 0
        self.frames, self.frames_with_face = 0, 0
        if enabled:
            os.makedirs(self.dir, exist_ok=True)

    def log(self, frame_idx, probs, intended):
        k = int(np.argmax(probs))
        self.pred_counts[self.classes[k]] += 1
        self.rows.append([round(time.time() - self.t0, 3), frame_idx, "" if intended is None else self.classes[intended],
                          self.classes[k], round(float(probs[k]), 4)] + [round(float(v), 4) for v in probs])
        if intended is not None:
            self.conf[intended, k] += 1
            self.intended_conf_sum[intended] += probs[intended]

    def save(self, mean_fps):
        summary = dict(frames=self.frames, frames_with_face=self.frames_with_face, mean_fps=round(mean_fps, 1),
                       predicted_distribution=dict(self.pred_counts), per_intended={})
        for i, c in enumerate(self.classes):
            n = int(self.conf[i].sum())
            if n:
                summary["per_intended"][c] = dict(frames=n, top1_agreement=round(float(self.conf[i, i]) / n, 3),
                                                  mean_prob_of_intended=round(float(self.intended_conf_sum[i]) / n, 3),
                                                  predicted_as={self.classes[j]: int(v) for j, v in enumerate(self.conf[i]) if v})
        tot = int(self.conf.sum())
        if tot:
            summary["overall_top1_agreement_on_declared_frames"] = round(float(np.trace(self.conf)) / tot, 3)
        if not self.enabled:
            return summary
        with open(os.path.join(self.dir, "predictions.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "frame", "intended", "predicted", "confidence"] + [f"p_{c}" for c in self.classes])
            w.writerows(self.rows)
        json.dump(summary, open(os.path.join(self.dir, "session_summary.json"), "w"), indent=2)
        if tot:
            with open(os.path.join(self.dir, "live_confusion.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["intended\\predicted"] + self.classes)
                for i, c in enumerate(self.classes):
                    w.writerow([c] + self.conf[i].tolist())
            try:  # optional figure for the report
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                rows = self.conf.sum(1, keepdims=True)
                norm = np.divide(self.conf, rows, out=np.zeros_like(self.conf, dtype=float), where=rows > 0)
                fig, ax = plt.subplots(figsize=(6.4, 5.2))
                im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
                ax.set_xticks(range(len(self.classes)))
                ax.set_xticklabels(self.classes, rotation=40)
                ax.set_yticks(range(len(self.classes)))
                ax.set_yticklabels(self.classes)
                for i in range(len(self.classes)):
                    for j in range(len(self.classes)):
                        if rows[i, 0]:
                            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                                    color="white" if norm[i, j] > 0.5 else "black")
                ax.set(xlabel="predicted by the app", ylabel="expression performed", title="Live webcam confusion matrix (row-normalised)")
                fig.colorbar(im)
                fig.tight_layout()
                fig.savefig(os.path.join(self.dir, "live_confusion.png"), dpi=200)
                plt.close(fig)
            except Exception:
                pass
        return summary


# ------------------------------------------------------------------------------------------------ drawing
def put_label(img, text, org, scale, fg, bg, thick=1):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x, y - th - base - 2), (x + tw + 6, y + 2), bg, -1)
    cv2.putText(img, text, (x + 3, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)


def draw_bars(img, probs, classes, sc):
    H, W = img.shape[:2]
    pw, rh = int(210 * sc), int(24 * sc)
    x0, y0 = W - pw - 10, 10
    ph = rh * len(classes) + int(10 * sc)
    roi = img[y0:y0 + ph, x0:x0 + pw]
    img[y0:y0 + ph, x0:x0 + pw] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
    top = int(np.argmax(probs))
    for i, c in enumerate(classes):
        y = y0 + int(5 * sc) + i * rh
        bw = int((pw - 100 * sc) * float(probs[i]))
        cv2.putText(img, c, (x0 + 6, y + int(15 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * sc, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(img, (x0 + int(78 * sc), y + 3), (x0 + int(78 * sc) + max(bw, 1), y + rh - 6), COLORS.get(c, (200, 200, 200)), -1)
        cv2.putText(img, f"{probs[i] * 100:4.0f}%", (x0 + pw - int(46 * sc), y + int(15 * sc)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42 * sc, (255, 255, 255) if i == top else (170, 170, 170), 1, cv2.LINE_AA)


def draw_frame(frame, results, st):
    img, a, H, W = frame, st["args"], frame.shape[0], frame.shape[1]
    sc = max(0.6, W / 800.0)
    for rank, (tid, (x, y, w, h), p) in enumerate(results):
        k = int(np.argmax(p))
        label, conf = st["classes"][k], float(p[k])
        low = conf < a.min_conf
        col = (140, 140, 140) if low else COLORS.get(label, (255, 255, 255))
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2 if rank else 3)
        text = f"{label.capitalize()}{'?' if low else ''} {conf * 100:.0f}%"
        put_label(img, text, (x, max(y - 4, int(22 * sc))), 0.65 * sc, (0, 0, 0), col, 2)
    if st["bars"] and results:
        draw_bars(img, results[0][2], st["classes"], sc)
    hud = [f"FPS {st['fps']:.0f} | faces {len(results)} | model {st['model_name']} | smoothing {'ON' if st['smooth_on'] else 'OFF'}"
           f"{' | TTA' if st['tta'] else ''}"]
    if not results:
        hud.append("No face detected - face the camera, add light, remove obstructions")
    if st["intended"] is not None:
        hud.append(f"PERFORMING: {st['classes'][st['intended']].upper()}  (0 = clear)")
    for i, line in enumerate(hud):
        put_label(img, line, (8, int(22 * sc) + i * int(24 * sc)), 0.5 * sc, (255, 255, 255), (0, 0, 0))
    if st["help"]:
        keys = "q quit | space pause | s screenshot | b bars | t smoothing | h help"
        keys2 = "perform + press: " + "  ".join(f"{i + 1}={c}" for i, c in enumerate(st["classes"])) + "  0=clear"
        put_label(img, keys2, (8, H - int(34 * sc)), 0.42 * sc, (255, 255, 255), (60, 60, 60))
        put_label(img, keys, (8, H - int(58 * sc)), 0.42 * sc, (255, 255, 255), (60, 60, 60))
    put_label(img, DISCLAIMER, (8, H - 8), 0.45 * sc, (255, 255, 255), (0, 0, 0))
    return img


# ------------------------------------------------------------------------------------------------- loop
def process_frame(frame, st):
    a = st["args"]
    if a.mirror:
        frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = detect_faces(st["cascade"], gray, a)
    probs = st["predictor"].predict([crop_face(gray, b, a.margin, st["clahe"]) for b in boxes]) if boxes else np.zeros((0, 7))
    results = st["tracker"].update(boxes, probs)
    st["session"].frames += 1
    if results:
        st["session"].frames_with_face += 1
        st["session"].log(st["frame_idx"], results[0][2], st["intended"])  # primary (largest) face only
    st["frame_idx"] += 1
    return draw_frame(frame, results, st), results


def make_state(a, predictor):
    classes = predictor.classes
    return dict(args=a, predictor=predictor, cascade=load_cascade(a.cascade), classes=classes, tracker=FaceTracker(smooth=a.smooth),
                clahe=cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)) if a.clahe else None,
                session=Session(classes, a.log_dir, enabled=not a.no_log), frame_idx=0, intended=None, bars=True, help=True,
                paused=False, smooth_on=a.smooth < 1.0, fps=0.0, model_name=predictor.name, tta=predictor.tta)


def open_source(a):
    """Returns (capture or None, is_image)."""
    src = a.source
    if os.path.splitext(src)[1].lower() in IMG_EXT:
        return None, True
    if src.isdigit():
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(int(src))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Could not open video source '{src}'. Check the camera index (try --source 1), that no other app is using "
                 "the camera, and that camera permission is granted to your terminal/Python.")
    return cap, False


def run(a, predictor):
    classes = predictor.classes
    st = make_state(a, predictor)
    src = a.source
    cap, is_image = open_source(a)
    win, writer, last, fps_hist, shots = "Facial Expression Recognition  (q to quit)", None, None, [], 0
    if not a.no_display:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print(f"Running | model {predictor.name} ({predictor.n_params:,} params) on {predictor.device} | TTA {predictor.tta} | "
          f"source {src} | logs -> {st['session'].dir if not a.no_log else 'disabled'}")
    try:
        while True:
            t0 = time.perf_counter()
            if last is None or (not st["paused"] and not is_image):
                if is_image:
                    frame = cv2.imread(src)
                    if frame is None:
                        sys.exit(f"Could not read image {src}")
                else:
                    ok, frame = cap.read()
                    if not ok:
                        print("End of stream / camera read failed.")
                        break
                last, _ = process_frame(frame, st)
                if writer is None and a.out and not is_image:
                    h, w = last.shape[:2]
                    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.record_fps, (w, h))
                if writer is not None:
                    writer.write(last)
            dt = time.perf_counter() - t0
            st["fps"] = 0.9 * st["fps"] + 0.1 / max(dt, 1e-6) if st["fps"] else 1.0 / max(dt, 1e-6)
            fps_hist.append(1.0 / max(dt, 1e-6))
            if a.no_display:
                if is_image or (a.max_frames and st["frame_idx"] >= a.max_frames):
                    break
                continue
            view = last.copy()
            if st["paused"]:
                put_label(view, "PAUSED", (8, view.shape[0] // 2), 0.9, (255, 255, 255), (0, 0, 200), 2)
            cv2.imshow(win, view)
            key = cv2.waitKey(1 if not st["paused"] else 30) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                st["paused"] = not st["paused"]
            elif key == ord("b"):
                st["bars"] = not st["bars"]
            elif key == ord("h"):
                st["help"] = not st["help"]
            elif key == ord("t"):
                st["smooth_on"] = not st["smooth_on"]
                st["tracker"].smooth = a.smooth if st["smooth_on"] else 1.0
            elif key == ord("s"):
                shots += 1
                os.makedirs(st["session"].dir, exist_ok=True)
                path = os.path.join(st["session"].dir, f"screenshot_{shots:02d}.png")
                cv2.imwrite(path, last)
                print("saved", path)
            elif ord("1") <= key <= ord("0") + len(classes):
                st["intended"] = key - ord("1")
            elif key == ord("0"):
                st["intended"] = None
            if a.max_frames and st["frame_idx"] >= a.max_frames:
                break
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    if is_image and a.out:
        cv2.imwrite(a.out, last)
    mean_fps = float(np.mean(fps_hist)) if fps_hist else 0.0
    summary = st["session"].save(mean_fps)
    print("\n=== Session summary ===")
    print(json.dumps(summary, indent=2))
    if not a.no_log:
        print("saved to", st["session"].dir)
    return summary


def benchmark(a, predictor):
    """Per-stage latency of the real pipeline (read -> detect -> preprocess -> CNN -> track/draw) on THIS machine."""
    st = make_state(a, predictor)
    cap, is_image = open_source(a)
    n_total = a.max_frames or 200
    stages = {k: [] for k in ["read", "detect", "preprocess", "model", "track+draw", "total"]}
    still = cv2.imread(a.source) if is_image else None
    warm = 15
    for i in range(n_total + warm):
        t0 = time.perf_counter()
        if is_image:
            frame = still.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                break
        t1 = time.perf_counter()
        if a.mirror:
            frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = detect_faces(st["cascade"], gray, a)
        t2 = time.perf_counter()
        faces = [crop_face(gray, b, a.margin, st["clahe"]) for b in boxes]
        t3 = time.perf_counter()
        probs = predictor.predict(faces) if faces else np.zeros((0, 7))
        t4 = time.perf_counter()
        results = st["tracker"].update(boxes, probs)
        draw_frame(frame, results, st)
        t5 = time.perf_counter()
        if i >= warm:
            for k, v in zip(stages, [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t5 - t0]):
                stages[k].append(v * 1e3)
    if cap is not None:
        cap.release()
    if not stages["total"]:
        sys.exit("No frames were processed - check --source.")
    rng = np.random.RandomState(0)
    face = [rng.randint(0, 255, (48, 48), dtype=np.uint8)]
    for _ in range(20):
        predictor.predict(face)
    m_only = []
    for _ in range(200):
        t = time.perf_counter()
        predictor.predict(face)
        m_only.append((time.perf_counter() - t) * 1e3)
    rows = {k: dict(mean_ms=round(float(np.mean(v)), 2), p95_ms=round(float(np.percentile(v, 95)), 2)) for k, v in stages.items()}
    rows["model only (1 face, incl. host<->device copy)"] = dict(mean_ms=round(float(np.mean(m_only)), 2), p95_ms=round(float(np.percentile(m_only, 95)), 2))
    out = dict(device=str(predictor.device), tta=predictor.tta, frames=len(stages["total"]), pipeline_fps=round(1000.0 / rows["total"]["mean_ms"], 1), stages=rows)
    print(f"\n=== Benchmark: {out['frames']} frames, device {out['device']}, TTA {out['tta']} ===")
    for k, v in rows.items():
        print(f"  {k:<48} mean {v['mean_ms']:>7.2f} ms   p95 {v['p95_ms']:>7.2f} ms")
    print(f"  => pipeline throughput {out['pipeline_fps']} FPS (excluding window display and camera exposure time)")
    if not a.no_log:
        os.makedirs(a.log_dir, exist_ok=True)
        path = os.path.join(a.log_dir, f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        json.dump(out, open(path, "w"), indent=2)
        print("saved", path)
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Real-time facial expression recognition (PUSL3123 Task 3)")
    p.add_argument("--model", default="models/final_model.pth", help="checkpoint produced by the Task 2 notebook")
    p.add_argument("--source", default="0", help="camera index, video file or image file")
    p.add_argument("--cascade", default=None, help="Haar cascade xml (default: OpenCV's frontal-face cascade)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--det-width", type=int, default=480, help="frame width used for detection (speed)")
    p.add_argument("--min-face", type=int, default=80, help="smallest face (px, full frame) to detect")
    p.add_argument("--scale-factor", type=float, default=1.1)
    p.add_argument("--min-neighbors", type=int, default=6, help="higher = fewer false positives, more misses")
    p.add_argument("--max-faces", type=int, default=3)
    p.add_argument("--margin", type=float, default=0.05, help="extra context around the detected box (fraction)")
    p.add_argument("--smooth", type=float, default=0.5, help="EMA weight on the newest frame (1.0 = no smoothing)")
    p.add_argument("--min-conf", type=float, default=0.0, help="below this confidence the label is shown greyed with '?'")
    p.add_argument("--clahe", action="store_true", help="local contrast equalisation of the face crop (experimental)")
    p.add_argument("--tta", choices=["auto", "on", "off"], default="auto", help="flip test-time augmentation (auto = checkpoint decision)")
    p.add_argument("--device", default=None, help="cpu or cuda (default: auto)")
    p.add_argument("--no-mirror", dest="mirror", action="store_false", help="do not flip the camera image")
    p.add_argument("--no-display", action="store_true", help="headless: no window (use with --out / --max-frames)")
    p.add_argument("--out", default=None, help="write the annotated video (mp4) or image to this path")
    p.add_argument("--record-fps", type=float, default=20.0)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--log-dir", default="session_logs")
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--temperature", type=float, default=None, help="softmax temperature (default: value stored in the checkpoint, else 1.0)")
    p.add_argument("--benchmark", action="store_true", help="measure per-stage latency on this machine (use --max-frames N, default 200)")
    p.add_argument("--selftest", action="store_true", help="load the model and detector, run a dummy inference, exit")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    predictor = Predictor(a.model, device=a.device, tta=a.tta, temperature=a.temperature)
    if a.selftest:
        load_cascade(a.cascade)
        p = predictor.predict([np.random.randint(0, 255, (48, 48), dtype=np.uint8) for _ in range(4)])
        assert p.shape == (4, 7) and np.allclose(p.sum(1), 1, atol=1e-4), "unexpected model output"
        print(f"SELFTEST OK | model '{predictor.name}' | {predictor.n_params:,} parameters | device {predictor.device} | "
              f"TTA {predictor.tta} | temperature {predictor.temp:.3f} | classes {predictor.classes} | config {predictor.cfg}")
        return
    if a.benchmark:
        benchmark(a, predictor)
        return
    run(a, predictor)


if __name__ == "__main__":
    main()
