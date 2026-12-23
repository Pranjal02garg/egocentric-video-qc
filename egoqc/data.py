"""Reading the dataset and caching per-clip results. Nothing here touches polygons/."""
import csv
import json
import pickle
from pathlib import Path


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_clips(root):
    """clip_id -> metadata, labels and file path, for all clips."""
    root = Path(root)
    labels = {c["clip_id"]: c["segments"] for c in json.loads((root / "annotations.json").read_text())["clips"]}
    return {m["clip_id"]: {"id": m["clip_id"], "split": m["split"], "kitchen": m["kitchen"], "fps": float(m["fps"]),
                           "n_frames": int(m["n_frames"]), "duration": float(m["duration_s"]),
                           "path": root / "clips" / m["split"] / f"{m['clip_id']}.mp4",
                           "labels": labels.get(m["clip_id"], [])}
            for m in read_csv(root / "metadata.csv")}


def cached(cache, stage, clip_id, fn):
    """Return the stored result of `fn()` for this clip, computing it once."""
    p = Path(cache) / stage / f"{clip_id}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    out = fn()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(out))
    tmp.rename(p)
    return out
