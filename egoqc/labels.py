"""Label review, stage 1: ask a vision-language model about the frames of every labelled action."""
import random

import cv2
import numpy as np

INTRO = "These frames are in time order from a head-mounted camera in a kitchen. "
GLOSS = {"take": "take or pick up", "put": "put down or place", "wash": "wash, rinse or wipe", "insert": "put in",
         "turn-on": "turn on", "turn-off": "turn off", "mix": "mix or stir", "dry": "dry", "remove": "remove",
         "break": "break or crack", "flip": "flip or turn over", "move": "move", "look": "look at or check"}


def noun_text(noun):
    """'board:chopping' -> 'chopping board'"""
    return " ".join(reversed(noun.split(":")))


def verb_text(verb):
    return GLOSS.get(verb, verb.replace("-", " "))


def q_action(verb, noun):
    return f'Is the person doing this action: "{verb_text(verb)} the {noun_text(noun)}"? Answer yes or no.'


def q_object(noun):
    return f"Is the person touching or using this object: {noun_text(noun)}? Answer yes or no."


class Frames:
    """Decoded frames of a clip, kept as JPEG so a whole clip costs about 15 MB instead of 240."""

    def __init__(self, clip, width=448):
        cap, self.fps, self.jpg = cv2.VideoCapture(str(clip["path"])), clip["fps"], []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            img = cv2.resize(img, (width, 256), interpolation=cv2.INTER_AREA)
            self.jpg.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
        cap.release()

    def window(self, start, end, n=6):
        """n frames spread over [start, end] s; short actions get a little context."""
        if end - start < 0.8:
            mid = (start + end) / 2
            start, end = mid - 0.4, mid + 0.4
        idx = np.clip((np.linspace(start, end, n) * self.fps).round().astype(int), 0, len(self.jpg) - 1)
        return [cv2.cvtColor(cv2.imdecode(self.jpg[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for i in idx]


def decoys(clip, vocab, k=2):
    """Known-wrong labels per segment, to calibrate against: wrong noun and wrong verb from the common classes."""
    out, own = [], {s["noun"] for s in clip["labels"]}
    for s in clip["labels"]:
        rng = random.Random(clip["id"] + s["segment_id"])
        nouns = rng.sample([n for n in vocab["nouns"] if n not in own], k)
        verbs = rng.sample([v for v in vocab["verbs"] if v != s["verb"]], k)
        out.append([(s["verb"], n) for n in nouns] + [(v, s["noun"]) for v in verbs])
    return out


def ask_clip(vlm, clip, vocab):
    """For each segment: P(yes) for every label of the clip in that segment's window, for the object alone,
    and for the decoys."""
    frames, segs = Frames(clip), clip["labels"]
    if not frames.jpg:
        return []
    pairs = list(dict.fromkeys((s["verb"], s["noun"]) for s in segs))
    fake, out = decoys(clip, vocab), []
    for i, s in enumerate(segs):
        qs = [q_action(*p) for p in pairs] + [q_object(s["noun"])] + [q_action(*p) for p in fake[i]]
        p = vlm.p_yes(frames.window(s["start_s"], s["end_s"]), INTRO, qs)
        n = len(pairs)
        out.append({"segment_id": s["segment_id"], "actions": dict(zip(pairs, p[:n])),
                    "given": p[pairs.index((s["verb"], s["noun"]))], "object": p[n],
                    "decoys": dict(zip(fake[i], p[n + 1:]))})
    return out


# ---- stage 2: look again at suspects ----------------------------------------------------------------------

SUSPECT = 0.1
SHIFTS = (-2.5, -1.75, 1.75, 2.5)


def foreign(first):
    """Nearly every label is rejected: the labels belong to another clip."""
    given = np.array([r["given"] for r in first])
    return len(given) >= 3 and (given < SUSPECT).mean() >= 0.7 and np.median(given) < 0.05


def review_clip(vlm, clip, first, vocab):
    """Evidence for each suspect: the given label asked again on denser frames, every other noun with the same
    verb, every other verb with the same noun, and the given label at shifted times."""
    suspects = [(s, r) for s, r in zip(clip["labels"], first) if r["given"] < SUSPECT]
    if not suspects or foreign(first):  # foreign labels need no second look
        return {"suspects": []}
    frames = Frames(clip)
    if not frames.jpg:
        return {"suspects": []}
    own = list(dict.fromkeys(s["noun"] for s in clip["labels"]))
    out = {"suspects": []}
    for s, r in suspects:
        a, b, verb, noun = s["start_s"], s["end_s"], s["verb"], s["noun"]
        nouns = [n for n in dict.fromkeys(own + vocab["nouns"]) if n != noun]
        verbs = [v for v in vocab["verbs"] if v != verb]
        p = vlm.p_yes(frames.window(a, b, 8), INTRO, [q_action(verb, noun), q_object(noun)]
                      + [q_action(verb, n) for n in nouns] + [q_object(n) for n in nouns]
                      + [q_action(v, noun) for v in verbs])
        k = len(nouns)
        shifted = {}
        for d in SHIFTS:
            if a + d >= -0.3 and b + d <= clip["duration"] + 0.3:
                shifted[d] = vlm.p_yes(frames.window(a + d, b + d), INTRO, [q_action(verb, noun)])[0]
        out["suspects"].append({"segment_id": s["segment_id"], "first": r["given"], "again": p[0], "object": p[1],
                                "nouns": {n: (p[2 + i], p[2 + k + i]) for i, n in enumerate(nouns)},
                                "verbs": dict(zip(verbs, p[2 + 2 * k:])), "shifts": shifted})
    return out
