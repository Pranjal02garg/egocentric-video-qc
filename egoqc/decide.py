"""Turn evidence into label flags and one verdict per clip."""
import numpy as np

from .labels import SUSPECT, foreign
from .score import label_result, verdict_cost

NO = 0.012       # the model all but rules the given label out, on both looks
SURE = 0.97      # another noun or verb fits clearly
REVIEW_SHARE = 0.25  # reviewers can take 20 of 80 clips


def unlabelled_share(clip, start, end, skip):
    """How much of [start, end] no other label covers."""
    t = np.linspace(start, end, 40)
    busy = np.zeros(40, bool)
    for s in clip["labels"]:
        if s["segment_id"] != skip:
            busy |= (t >= s["start_s"]) & (t <= s["end_s"])
    return 1 - busy.mean()


def explain(clip, s, r, vocab_verbs):
    """The best other explanation for one suspect: (problem, corrected label, note), or None."""
    fix = {"verb": s["verb"], "noun": s["noun"], "start_s": s["start_s"], "end_s": s["end_s"]}
    # Right action at the wrong time: it fits earlier or later, where nothing else is labelled
    late = [d for d, p in r["shifts"].items() if p >= 0.85
            and unlabelled_share(clip, s["start_s"] + d, s["end_s"] + d, s["segment_id"]) > 0.6]
    if late:
        best = max(late, key=r["shifts"].get)
        same = [d for d in r["shifts"] if d * best > 0 and r["shifts"][d] >= 0.5]
        d = np.average(same, weights=[r["shifts"][x] for x in same])
        fix["start_s"] = round(max(0.0, s["start_s"] + d), 2)
        fix["end_s"] = round(min(clip["duration"], s["end_s"] + d), 2)
        return "wrong_timing", fix, f"fits {d:+.1f} s from the label"
    # Object confirmed, another verb fits. Only for verbs common enough for the model to judge
    verb, p = max(r["verbs"].items(), key=lambda x: x[1])
    if r["object"] > 0.9:
        if p >= SURE and s["verb"] in vocab_verbs:
            return "wrong_verb", {**fix, "verb": verb}, f"looks like '{verb}'"
        return None
    # The object is not there. If other labels in the clip use the same noun, the model more likely
    # does not know the word than the annotator got it wrong several times
    if r["object"] > 0.1 or sum(x["noun"] == s["noun"] for x in clip["labels"]) > 1:
        return None
    noun, (action, touch) = max(r["nouns"].items(), key=lambda x: x[1][0] * x[1][1])
    if min(action, touch) >= SURE:
        return "wrong_noun", {**fix, "noun": noun}, f"object looks like '{noun}'"
    if max(r["first"], r["again"]) < 0.001:
        return "invented_action", fix, "neither the object nor the action is seen"
    return None


def label_flags(clip, first, second, playable, vocab_verbs):
    """(rows for label_flags.csv, doubt 0-1 that a wrong label went unflagged)."""
    if not first or not playable:  # cut-off or sideways clips fail anyway, and their labels cannot be judged
        return [], 0.0
    if foreign(first):
        return [{"clip_id": clip["id"], "segment_id": "", "problem": "labels_from_other_clip",
                 "note": f"{sum(r['given'] < SUSPECT for r in first)} of {len(first)} labels do not match the video"}], 0.0
    rows, doubt, segs = [], 0.0, {s["segment_id"]: s for s in clip["labels"]}
    for r in second["suspects"]:
        s, worst = segs[r["segment_id"]], max(r["first"], r["again"])
        if worst > NO:
            continue
        found = explain(clip, s, r, vocab_verbs)
        if found:
            problem, fix, note = found
            rows.append({"clip_id": clip["id"], "segment_id": s["segment_id"], "problem": problem, **fix,
                         "note": f"given '{s['verb']} {s['noun']}' {s['start_s']:.1f}-{s['end_s']:.1f} s; {note}"})
        elif sum(x["noun"] == s["noun"] for x in clip["labels"]) == 1 or r["object"] > 0.9:
            doubt = max(doubt, 1 - worst)
    return rows, doubt


def verdict(clip, found, flags, doubt):
    problems = list(dict.fromkeys(p for p, _, _ in found)) + (["wrong_labels"] if flags else [])
    notes = [f"{p}: {n}" for p, _, n in found] + [f"{f['problem']} {f['segment_id']}".strip() + f": {f['note']}" for f in flags]
    v = "fail" if flags or any(level == "fail" for _, level, _ in found) else "review" if found else "pass"
    if v == "pass" and doubt:
        v, notes = "review", ["a label could not be confirmed"]
    return {"clip_id": clip["id"], "verdict": v, "defects": ";".join(problems), "note": "; ".join(notes),
            "doubt": doubt if v == "review" and not found else None}


def keep_budget(rows):
    """Clips under review only for an unconfirmed label go back to pass, least doubtful first, until reviews fit."""
    spare = sorted((r for r in rows if r["doubt"] is not None), key=lambda r: r["doubt"])
    over = sum(r["verdict"] == "review" for r in rows) - int(REVIEW_SHARE * len(rows))
    for r in spare[:max(0, over)]:
        r["verdict"], r["note"] = "pass", "passed to stay within the review budget; a label was not confirmed"
    for r in rows:
        r.pop("doubt")


def report(key, predictions, flags):
    truth = {c: k["verdict"] for c, k in key.items()}
    ours = {c: predictions[c]["verdict"] for c in key}
    wrong = {c: (k["label_segment"], k["label_problem"]) for c, k in key.items() if k["label_problem"]}
    return {"clips": len(key), "agree": sum(truth[c] == ours[c] for c in key), "cost": verdict_cost(truth, ours),
            "bad_clips_passed": [c for c in key if truth[c] != "pass" and ours[c] == "pass"],
            "disagreements": {c: f"truth {truth[c]}, ours {ours[c]}" for c in key if truth[c] != ours[c]},
            "labels": label_result(wrong, [f for f in flags if f["clip_id"] in key])}
