#!/usr/bin/env python3
"""Check every clip and write predictions.csv, label_flags.csv and polygon_flags.csv.

    python run.py --data path/to/egoqc_takehome_v1

Results per clip and stage are kept in cache/, so an interrupted run carries on where it stopped.
Delete cache/ to recompute everything from the clips.
"""
import argparse
import gc
import json
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from egoqc import checks, decide, score
from egoqc.data import cached, load_clips, read_csv


def signals_job(args):
    import cv2

    from egoqc import signals
    clip, cache = args
    cv2.setNumThreads(1)
    return clip["id"], cached(cache, "signals", clip["id"], lambda: {
        "probe": signals.probe(clip["path"]), "sig": signals.frame_signals(clip["path"]),
        "jump": signals.jump_signal(clip["path"])})


def missing(clips, cache, stage):
    return [c for c in clips if not (Path(cache) / stage / f"{c['id']}.pkl").exists()]


def stage_hands(clips, cache):
    det = None
    if missing(clips, cache, "hands"):
        from egoqc.hands import HandDetector, sample_frames
        det = HandDetector()

    def look(c):
        t, frames = sample_frames(c["path"], c["fps"])
        return {"t": t, "boxes": det.boxes(frames)}
    out = {c["id"]: cached(cache, "hands", c["id"], lambda: look(c)) for c in clips}
    del det
    gc.collect()
    return out


def stage_labels(clips, cache, vocab):
    from egoqc import labels
    vlm = None
    if missing(clips, cache, "labels") or missing(clips, cache, "review"):
        from egoqc.vlm import VLM
        vlm = VLM()
    first, second = {}, {}
    for c in clips:
        first[c["id"]] = cached(cache, "labels", c["id"], lambda: labels.ask_clip(vlm, c, vocab))
        second[c["id"]] = cached(cache, "review", c["id"],
                                 lambda: labels.review_clip(vlm, c, first[c["id"]], vocab))
    return first, second


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default="outputs", type=Path)
    ap.add_argument("--cache", default="cache", type=Path)
    ap.add_argument("--clips", nargs="*", help="only these clip ids (default: all)")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--no-outlines", action="store_true", help="skip the bonus")
    a = ap.parse_args()

    everything = load_clips(a.data)
    clips = [c for c in everything.values() if not a.clips or c["id"] in a.clips]
    # the most used classes over all given labels: candidates for corrections, and decoys for calibration
    count = [Counter(s[k] for c in everything.values() for s in c["labels"]) for k in ("noun", "verb")]
    vocab = {"nouns": [n for n, _ in count[0].most_common(40)], "verbs": [v for v, _ in count[1].most_common(14)]}

    def timed(name, fn):
        t = time.time()
        r = fn()
        print(f"{name}: {len(clips)} clips, {time.time() - t:.0f} s", flush=True)
        return r

    def signals():
        with Pool(a.workers) as pool:
            return dict(pool.imap_unordered(signals_job, [(c, a.cache) for c in clips]))
    sig = timed("signals", signals)
    hands = timed("hands", lambda: stage_hands(clips, a.cache))
    first, second = timed("labels", lambda: stage_labels(clips, a.cache, vocab))

    predictions, flags = [], []
    for c in clips:
        x = sig[c["id"]]
        found = checks.video(c, x, hands[c["id"]])
        playable = not any(p == "broken_file" and "uneven" not in n for p, _, n in found)
        mine, doubt = decide.label_flags(c, first[c["id"]], second[c["id"]], playable, vocab["verbs"])
        flags += mine
        predictions.append(decide.verdict(c, found, mine, doubt))
    a.out.mkdir(exist_ok=True)
    for part in ("dev", "eval"):
        decide.keep_budget([p for p, c in zip(predictions, clips) if c["split"] == part])
    split = {c["id"]: c["split"] for c in clips}
    for name, header, rows in (
            ("predictions", ["clip_id", "verdict", "defects", "note"], predictions),
            ("label_flags", ["clip_id", "segment_id", "problem", "verb", "noun", "start_s", "end_s", "note"], flags)):
        for s, prefix in (("eval", ""), ("dev", "dev_")):
            score.write_csv(a.out / f"{prefix}{name}.csv", header, [r for r in rows if split[r["clip_id"]] == s])

    if not a.no_outlines:
        from egoqc import outlines
        rows = timed("outlines", lambda: outlines.run(a.data, clips, hands, a.cache))
        for s, prefix in (("eval", ""), ("dev", "dev_")):
            score.write_csv(a.out / f"{prefix}polygon_flags.csv",
                            ["clip_id", "frame", "object", "problem", "correct_name", "polygon", "note"],
                            [r for r in rows if split[r["clip_id"]] == s])

    key = {r["clip_id"]: r for r in read_csv(a.data / "dev_quality_key.csv") if r["clip_id"] in split}
    if key:
        report = decide.report(key, {p["clip_id"]: p for p in predictions}, flags)
        (a.out / "dev_report.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))
    n = Counter(p["verdict"] for p in predictions if split[p["clip_id"]] == "eval")
    print("eval verdicts:", dict(n), "| label flags:", sum(split[f["clip_id"]] == "eval" for f in flags))


if __name__ == "__main__":
    main()
