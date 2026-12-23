"""Per-frame picture signals and container facts. One decode pass per clip, no models."""
import json
import subprocess

import cv2
import numpy as np

W, H = 428, 240


def probe(path):
    """Container facts: stream size, rotation flag, packet timestamps, decode errors."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
         "stream=width,height:stream_side_data=rotation:packet=pts_time", "-of", "json", str(path)],
        capture_output=True, text=True)
    info = json.loads(r.stdout or "{}")
    stream = (info.get("streams") or [{}])[0]
    pts = sorted(float(p["pts_time"]) for p in info.get("packets", []) if "pts_time" in p)
    rotation = next((s["rotation"] for s in stream.get("side_data_list", []) if "rotation" in s), 0)
    return {"width": stream.get("width", 0), "height": stream.get("height", 0),
            "rotation": int(rotation), "pts": pts, "error": r.stderr.strip()[:200]}


def reblur(gray):
    """No-reference blur (Crete et al. 2007): 0 sharp, 1 smeared. Worst of the two axes,
    because motion blur wipes out detail along one direction only."""
    g = gray.astype(np.float32)
    out = []
    for k, ax in (((9, 1), 1), ((1, 9), 0)):
        b = cv2.blur(g, k)
        d, db = np.abs(np.diff(g, axis=ax)), np.abs(np.diff(b, axis=ax))
        out.append(1 - np.maximum(0, d - db).sum() / (d.sum() + 1e-6))
    return max(out)


def frame_signals(path):
    """Arrays with one value per decoded frame. `flow` and `diff` compare with the previous frame."""
    cap = cv2.VideoCapture(str(path))
    rows, prev = [], None
    while True:
        ok, img = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        flow = diff = resid = 0.0
        if prev is not None:
            diff = float(cv2.absdiff(gray, prev).mean())
            pts = cv2.goodFeaturesToTrack(prev, 150, 0.01, 8)
            if pts is not None:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, winSize=(21, 21), maxLevel=4)
                v = (nxt - pts)[st.ravel() == 1].reshape(-1, 2)
                if len(v):
                    med = np.median(v, axis=0)
                    flow = float(np.hypot(*med))
                    resid = float(np.percentile(np.hypot(*(v - med).T), 75))
        rows.append((gray.mean(), cv2.Laplacian(gray, cv2.CV_32F).var(), reblur(gray), diff, flow, resid,
                     gray.std()))
        prev = gray
    cap.release()
    a = np.array(rows, np.float32).reshape(-1, 7)
    return dict(zip(("bright", "lap", "blur", "diff", "flow", "resid", "contrast"), a.T))


def jump_signal(path):
    """Strongest cut in the clip: (change against neighbours, size in frames of normal motion, frame)."""
    cap, f = cv2.VideoCapture(str(path)), []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (214, 120), interpolation=cv2.INTER_AREA)
        f.append(cv2.GaussianBlur(small, (3, 3), 0))
    cap.release()
    return find_jump(f)


def find_jump(f):
    def change(i, j):
        return float(cv2.absdiff(f[i], f[j]).mean())

    n, best = len(f), (0.0, 0, 0)
    step = [0.0] + [change(i, i - 1) for i in range(1, n)]
    for t in range(4, n - 4):
        ratio = step[t] / (max(step[t - 4:t] + step[t + 1:t + 5]) + 0.7)
        if ratio < 1.3:
            continue
        before = next((k for k in range(1, 26) if t - 1 - k < 0 or change(t - 1 - k, t - 1) >= step[t]), 26)
        after = next((k for k in range(1, 26) if t + k >= n or change(t + k, t) >= step[t]), 26)
        equiv = min(before, after)
        if ratio * min(equiv, 8) > best[0] * min(best[1], 8):
            best = (ratio, equiv, t)
    return best
