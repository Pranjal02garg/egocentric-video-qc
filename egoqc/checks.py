"""Video checks. Each returns findings (problem, level, note) with level "fail" or "review".
Limits in seconds and frames come from the dataset README; signal thresholds were set on dev clips."""
import numpy as np


def runs(mask):
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask).astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def longest(mask):
    return max(runs(mask), key=lambda r: r[1] - r[0], default=(0, 0))


def rolling(x, k):
    return np.convolve(x, np.ones(k) / k, "valid") if len(x) >= k else np.array([x.mean()] if len(x) else [0.0])


def check_file(clip, probe, n_decoded):
    fps, out = clip["fps"], []
    if n_decoded < 0.95 * clip["n_frames"]:
        out.append(("broken_file", "fail", f"only {n_decoded} of {clip['n_frames']} frames play"))
    if probe["rotation"] % 360 or probe["width"] < probe["height"]:
        out.append(("broken_file", "fail", f"plays rotated ({probe['rotation']} degrees)"))
    gaps = np.diff(probe["pts"]) * fps
    uneven = float((abs(gaps - 1) > 0.3).mean()) if len(gaps) else 1.0
    if uneven > 0.05:
        out.append(("broken_file", "fail", f"uneven timing on {uneven:.0%} of frames"))
    return out


def check_freeze(clip, sig):
    a, b = longest(sig["diff"][1:] < 0.2)
    n, t = b - a, a / clip["fps"]
    if n < 8:
        return []
    return [("dropped_or_frozen_frames", "fail" if n >= 13 else "review", f"{n} repeated frames at {t:.1f} s")]


def check_jump(clip, jump):
    """A cut: the picture changes >3x more than in any nearby frame pair, by as much as `equiv` frames of
    normal motion. `equiv` overstates small cuts (5 missing frames read as 11 on dev), hence the limits."""
    ratio, equiv, frame = jump
    if ratio < 3 or equiv < 9:
        return []
    return [("dropped_or_frozen_frames", "fail" if equiv >= 13 else "review",
             f"action jumps at {frame / clip['fps']:.1f} s")]


def check_dark(clip, sig):
    b, fps = sig["bright"], clip["fps"]
    dark = b < max(40, 0.55 * np.median(b))
    a, z = longest(dark)
    if (z - a) / fps < 1.2:
        return []
    return [("dark", "review", f"dark for {(z - a) / fps:.1f} s from {a / fps:.1f} s")]


def check_blur(clip, sig):
    fps, blur = clip["fps"], sig["blur"]
    if not len(blur):
        return []
    k = int(fps)
    sustained = rolling(blur, int(2.5 * fps)).max()
    # smear that camera motion does not explain: 1 s mean blur above the clip's own level, minus motion's share
    motion = rolling(np.minimum(sig["flow"] + sig["resid"], 30), k)
    extra = (rolling(blur, k) - np.median(blur) - 0.02 * motion).max()
    smeared_s = (blur > 0.5).sum() / fps
    note = f"{smeared_s:.1f} s smeared in total"
    if sustained > 0.6 or extra > 0.28 or smeared_s > 5:
        return [("motion_blur", "fail", note)]
    if extra > 0.15 or smeared_s > 1.25:
        return [("motion_blur", "review", note)]
    return []


def hand_scores(hands, sig):
    """Best hand evidence per sampled frame: detector score, discounted when the box has little skin colour.
    Skin colour is ignored in dark frames, where it cannot be read."""
    out, n = [], len(sig["bright"])
    for i, b in enumerate(hands["boxes"]):
        b = b[(b[:, 4] - b[:, 2]) * (b[:, 5] - b[:, 3]) < 0.6]
        dark = sig["bright"][min(int(i / len(hands["boxes"]) * n), n - 1)] < 45
        out.append(max((r[0] * (1 if dark else min(1, r[1] / 0.4)) for r in b), default=0.0))
    return np.array(out)


def check_hands(clip, hands, sig):
    t = hands["t"]
    if len(t) < 3:
        return []
    away = hand_scores(hands, sig) < 0.36
    share = away.mean()
    for i in range(1, len(away) - 1):  # one lone sighting does not end a gap
        away[i] |= away[i - 1] and away[i + 1]
    a, b = longest(away)
    gap = (b - a) * (t[1] - t[0])
    note = f"no hands for {gap:.1f} s from {t[min(a, len(t) - 1)]:.1f} s, {share:.0%} of clip"
    if share >= 0.5 or gap >= 8:
        return [("hands_not_visible", "fail", note)]
    return [("hands_not_visible", "review", note)] if gap >= 4 else []


def check_activity(clip):
    """Labels that say nothing, or almost nothing, happens."""
    busy = np.zeros(int(clip["duration"] * 10) + 1, bool)
    for s in clip["labels"]:
        busy[int(s["start_s"] * 10):int(s["end_s"] * 10) + 1] = True
    if not clip["labels"]:
        return [("no_task", "fail", "no action in the clip")]
    return [("sparse_activity", "review", f"actions fill {busy.mean():.0%} of the clip")] if busy.mean() < 0.35 else []


def video(clip, x, hands):
    """All video findings for one clip."""
    sig = x["sig"]
    out = check_file(clip, x["probe"], len(sig["blur"]))
    if not len(sig["blur"]):
        return out
    return (out + check_freeze(clip, sig) + check_jump(clip, x["jump"]) + check_dark(clip, sig)
            + check_blur(clip, sig) + check_hands(clip, hands, sig) + check_activity(clip))
