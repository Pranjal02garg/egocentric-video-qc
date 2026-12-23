"""Bonus: wrong hand and object outlines, found from how they move over time.
This is the only module that reads polygons/. Verdicts and label flags never import it."""
import json
from pathlib import Path

import cv2
import numpy as np

from .data import cached

HANDS = ("left hand", "right hand")


def load(root, clip_id):
    p = Path(root) / "polygons" / f"{clip_id}.json"
    return json.loads(p.read_text())["frames"] if p.exists() else []


def points(o):
    return np.concatenate([np.array(s, float).reshape(-1, 2) for s in o["segments"] if len(s)])


def shape(o):
    p = points(o)
    lo, hi = p.min(0), p.max(0)
    return np.r_[(lo + hi) / 2, hi - lo]


def video_motion(path, frames):
    """Median picture motion (dx, dy in 854x480 pixels) between consecutive outlined frames."""
    cap, want, imgs, k = cv2.VideoCapture(str(path)), set(frames), {}, 0
    while cap.grab():
        if k in want:
            imgs[k] = cv2.resize(cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY), (427, 240))
        k += 1
    cap.release()
    out = {}
    for a, b in zip(frames, frames[1:]):
        if a not in imgs or b not in imgs or b - a > 5:
            continue
        p = cv2.goodFeaturesToTrack(imgs[a], 200, 0.01, 7)
        if p is None:
            continue
        q, ok, _ = cv2.calcOpticalFlowPyrLK(imgs[a], imgs[b], p, None, winSize=(25, 25), maxLevel=4)
        d = (q - p)[ok.ravel() == 1].reshape(-1, 2)
        if len(d) > 10:
            m = np.median(d, 0)
            out[b] = (m * 2, float(np.median(np.hypot(*(d - m).T))) * 2)
    return out


def translate(o, d):
    """Largest piece of the outline, moved by d, as a list of points."""
    s = max(o["segments"], key=len)
    return np.clip(np.array(s, float) + d, 0, [853, 479]).round().astype(int).tolist()


def find(frames, motion, hand_at):
    """Suspect outlines of one clip. `motion` from video_motion; `hand_at(frame, xy)` says whether the hand
    detector sees a hand near a point."""
    F = [f["frame"] for f in frames]
    obj = [{o["name"]: o for o in f["objects"] if o["segments"]} for f in frames]
    box = [{n: shape(o) for n, o in d.items()} for d in obj]
    out = []

    # Left and right hands swapped: both hands jump to where the other one was, twice (in and out)
    L, R = HANDS
    cross = []
    for i in range(1, len(F)):
        if F[i] - F[i - 1] == 5 and all(h in b for h in HANDS for b in box[i - 1:i + 1]):
            a, b = box[i - 1], box[i]
            stay = np.linalg.norm(b[L][:2] - a[L][:2]) + np.linalg.norm(b[R][:2] - a[R][:2])
            swap = np.linalg.norm(b[L][:2] - a[R][:2]) + np.linalg.norm(b[R][:2] - a[L][:2])
            if stay > 200 and stay > 2.5 * swap:
                cross.append(i)
    if cross:
        i = cross[0]
        # two crossings bound the swap; with one, hands are wrong on the side where left is right of right
        wrong_after = len(cross) > 1 or box[i][L][0] > box[i][R][0]
        k = i if wrong_after else i - 1
        for a, b in (HANDS, HANDS[::-1]):
            out.append({"frame": F[k], "object": a, "problem": "left_right_swapped", "correct_name": b})

    # Per-object jump that the picture and the other objects do not make
    jumps = {}
    for i in range(1, len(F)):
        if F[i] not in motion or F[i] - F[i - 1] != 5:
            continue
        m, spread = motion[F[i]]
        for n in box[i]:
            if n in box[i - 1] and n not in HANDS:
                a, b = box[i - 1][n], box[i][n]
                resize = np.abs(b[2:] - a[2:]).max() / (max(a[2:].max(), 1))
                jumps.setdefault(n, []).append((i, b[:2] - a[:2] - m, spread, resize))
    all_jump = {}
    for n, js in jumps.items():
        for i, d, spread, _ in js:
            all_jump.setdefault(i, []).append((n, d, spread))
    # Whole frame out of step: most objects jump together, in and out, while the picture does not
    cut = [i for i, v in all_jump.items() if len(v) >= 2 and
           np.linalg.norm(np.median([d for _, d, _ in v], 0)) > max(30, 4 * v[0][2])
           and np.mean([np.linalg.norm(d) > 20 for _, d, _ in v]) > 0.7]
    size = {i: np.linalg.norm(np.median([d for _, d, _ in all_jump[i]], 0)) for i in cut}
    pair = max(((a, b) for a in cut for b in cut if 6 <= b - a <= 20), key=lambda p: min(size[p[0]], size[p[1]]),
               default=None)
    if pair:
        i = pair[0]
        n = max((x for x in obj[i] if x in obj[i - 1] and x not in HANDS), key=lambda x: box[i][x][2:].prod())
        out.append({"frame": F[i], "object": n, "problem": "outline_from_other_frame",
                    "polygon": translate(obj[i - 1][n], motion[F[i]][0])})
        return out

    # One outline shifted: it jumps away and later jumps back by the same amount, keeping its size
    for n, js in jumps.items():
        big = [(i, d) for i, d, spread, rs in js if np.linalg.norm(d) > max(20, 3 * spread) and rs < 0.12]
        size = {i: np.linalg.norm(d) for i, d, _, _ in js}
        hit = next(((a, b) for a, da in big for b, db in big if 6 <= b - a <= 20
                    and np.linalg.norm(da + db) < 0.35 * np.linalg.norm(da)
                    # in between, the outline follows the picture as calmly as outlines normally do
                    and np.median([size[i] for i in size if a < i < b] or [99]) < 0.25 * np.linalg.norm(da)
                    and max([size[i] for i in size if a - 4 < i < b + 4 and i not in (a, b)] or [99])
                    < 0.8 * min(size[a], size[b])), None)
        if hit:
            i = hit[0]
            d = next(d for j, d in big if j == i)
            out.append({"frame": F[i], "object": n, "problem": "shifted_outline", "polygon": translate(obj[i][n], -d)})

    # A hand disappears and comes back in the same place, and the detector still sees a hand there
    for h in HANDS:
        have = [i for i in range(len(F)) if h in box[i]]
        for a, b in zip(have, have[1:]):
            gap = F[b] - F[a]
            if not 30 <= gap <= 100:
                continue
            p, q = box[a][h][:2], box[b][h][:2]
            edge = min(box[a][h][0], 854 - box[a][h][0], box[b][h][0], 854 - box[b][h][0])
            if np.linalg.norm(p - q) > 120 or edge < 60:  # a hand near the side may simply have left
                continue
            mids = F[a + 1:b]
            seen = [hand_at(f, p + (q - p) * (f - F[a]) / gap) for f in mids]
            seen = [s for s in seen if s is not None]
            if seen and len(seen) >= 2 and np.mean(seen) >= 0.75:
                m = motion.get(F[a + 1], (np.zeros(2), 0))[0]
                out.append({"frame": F[a + 1], "object": h, "problem": "missing_hand",
                            "polygon": translate(obj[a][h], m)})
    return out


def hand_lookup(hands, fps):
    """hand_at(frame, xy) from the hand detector's boxes; None when that moment was not sampled."""
    def at(frame, xy):
        i = int(np.abs(hands["t"] - frame / fps).argmin())
        if abs(hands["t"][i] - frame / fps) > 0.12:
            return None
        x, y = xy[0] / 854, xy[1] / 480
        return any(s > 0.35 and x0 - .05 < x < x1 + .05 and y0 - .05 < y < y1 + .05 and (x1 - x0) * (y1 - y0) < 0.5
                   for s, _, x0, y0, x1, y1 in hands["boxes"][i])
    return at


def run(root, clips, hands, cache):
    rows = []
    for c in clips:
        frames = load(root, c["id"])
        if not frames:
            continue
        motion = cached(cache, "motion", c["id"], lambda: video_motion(c["path"], [f["frame"] for f in frames]))
        for r in find(frames, motion, hand_lookup(hands[c["id"]], c["fps"])):
            if "polygon" in r:
                r["polygon"] = json.dumps(r["polygon"])
            rows.append({"clip_id": c["id"], **r})
    return rows
