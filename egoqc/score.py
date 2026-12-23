"""The brief's scores, for clips with known answers."""
import csv

COST = {("pass", "pass"): 0, ("pass", "review"): 1, ("pass", "fail"): 2,
        ("fail", "pass"): 10, ("fail", "review"): 1, ("fail", "fail"): 0,
        ("review", "pass"): 5, ("review", "review"): 1, ("review", "fail"): 1}  # (truth, ours)


def verdict_cost(truth, ours, budget_share=20 / 80):
    """Total cost, with 4 more per review beyond a quarter of the clips (20 of 80 in the brief)."""
    reviews = sum(ours[c] == "review" for c in truth)
    return sum(COST[truth[c], ours[c]] for c in truth) + 4 * max(0, reviews - int(budget_share * len(truth)))


def label_result(truth, flags):
    """truth: clip -> (segment or "", kind). flags: rows of label_flags.csv for the same clips.
    The dev key has no corrected labels, so corrections are not scored here."""
    hit = kind = 0
    for clip, (segment, problem) in truth.items():
        rows = [f for f in flags if f["clip_id"] == clip and
                (f["segment_id"] == segment or problem == "labels_from_other_clip" == f["problem"])]
        hit += bool(rows)
        kind += any(f["problem"] == problem for f in rows)
    precision, recall = hit / max(len(flags), 1), hit / max(len(truth), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"wrong_labels": len(truth), "flags": len(flags), "found": hit, "precision": round(precision, 2),
            "recall": round(recall, 2), "f1": round(f1, 2), "kind": round(kind / max(len(truth), 1), 2)}


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, header, restval="")
        w.writeheader()
        w.writerows(rows)
