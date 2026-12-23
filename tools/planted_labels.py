"""How well does label review find mistakes it was not designed on?

Plants one random mistake at a time in dev clips whose labels are right, and runs both looks and the flagging
rule on it. Needs the dev clips in cache/ first (run.py).

    python tools/planted_labels.py --data path/to/egoqc_takehome_v1
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from egoqc import decide, labels
from egoqc.data import cached, load_clips, read_csv

KINDS = ("wrong_noun", "wrong_verb", "wrong_timing", "invented_action")


def plant(clip, kind, vocab, rng):
    """(clip with one mistake, its segment id, the right label), or None when it does not fit."""
    segs = [dict(s) for s in clip["labels"]]
    s = rng.choice(segs)
    true = dict(s)
    if kind == "wrong_noun":
        s["noun"] = rng.choice([n for n in vocab["nouns"] if n not in {x["noun"] for x in segs}])
    elif kind == "wrong_verb":
        s["verb"] = rng.choice([v for v in vocab["verbs"] if v != s["verb"]])
    elif kind == "wrong_timing":
        d = rng.choice([-1, 1]) * rng.uniform(1.5, 2.5)
        if s["start_s"] + d < 0 or s["end_s"] + d > clip["duration"]:
            return None
        s["start_s"], s["end_s"] = s["start_s"] + d, s["end_s"] + d
    else:
        ends = [0.0] + [max(x["end_s"] for x in segs[:i + 1]) for i in range(len(segs))]
        starts = [x["start_s"] for x in segs] + [clip["duration"]]
        free = [(a, b) for a, b in zip(ends, starts) if b - a >= 1.5]
        if not free:
            return None
        a, b = rng.choice(free)
        s = {"segment_id": "new", "start_s": a + 0.2, "end_s": min(b - 0.1, a + 2.2),
             "verb": rng.choice(vocab["verbs"]),
             "noun": rng.choice([n for n in vocab["nouns"] if n not in {x["noun"] for x in segs}])}
        true = dict(s)
        segs.append(s)
    return {**clip, "labels": segs}, s["segment_id"], true


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--cache", default="cache", type=Path)
    a = ap.parse_args()
    clips = load_clips(a.data)
    key = {r["clip_id"]: r for r in read_csv(a.data / "dev_quality_key.csv")}
    count = [Counter(s[k] for c in clips.values() for s in c["labels"]) for k in ("noun", "verb")]
    vocab = {"nouns": [n for n, _ in count[0].most_common(40)], "verbs": [v for v, _ in count[1].most_common(14)]}
    good = [c for c in clips.values() if c["id"] in key and not key[c["id"]]["label_problem"]
            and key[c["id"]]["defects"] in ("", "dropped_or_frozen_frames") and len(c["labels"]) > 2]
    vlm, result = None, defaultdict(list)
    for i, c in enumerate(good):
        for j in range(2):
            kind = KINDS[(i + 2 * j) % 4]
            made = plant(c, kind, vocab, random.Random(c["id"] + kind))
            if not made:
                continue
            bad, sid, true = made

            def look():
                nonlocal vlm
                if vlm is None:
                    from egoqc.vlm import VLM
                    vlm = VLM()
                s = next(x for x in bad["labels"] if x["segment_id"] == sid)
                p = vlm.p_yes(labels.Frames(c).window(s["start_s"], s["end_s"]), labels.INTRO,
                              [labels.q_action(s["verb"], s["noun"]), labels.q_object(s["noun"])])
                first = [{"segment_id": x["segment_id"], "given": p[0] if x is s else 1.0} for x in bad["labels"]]
                return first, labels.review_clip(vlm, bad, first, vocab)
            first, second = cached(a.cache, "planted", f"{c['id']}_{kind}", look)
            flags, _ = decide.label_flags(bad, first, second, True, vocab["verbs"])
            f = flags[0] if flags else None
            fixed = bool(f) and (kind == "invented_action" or (f["verb"], f["noun"]) == (true["verb"], true["noun"])
                                 and abs(f["start_s"] - true["start_s"]) <= 1 and abs(f["end_s"] - true["end_s"]) <= 1)
            result[kind].append((bool(f), bool(f) and f["problem"] == kind, fixed and f["problem"] == kind))
            s = next(x for x in bad["labels"] if x["segment_id"] == sid)
            print(c["id"], kind, f"{s['verb']} {s['noun']} (true {true['verb']} {true['noun']})",
                  f"p {min(r['given'] for r in first):.3f}", "->", f["problem"] if f else "missed", flush=True)
    print(json.dumps({k: {"planted": len(v), "found": sum(x[0] for x in v), "right_kind": sum(x[1] for x in v),
                          "corrected": sum(x[2] for x in v)} for k, v in result.items()}, indent=1))


if __name__ == "__main__":
    main()
