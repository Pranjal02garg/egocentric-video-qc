"""Hand visibility: open-vocabulary detection of "hand" on a few frames per second."""
import cv2
import numpy as np
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL = "IDEA-Research/grounding-dino-tiny"
FPS = 1.5


def skin_mask(rgb):
    """Rough skin colour in YCrCb, wide enough for light and dark skin."""
    c = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    return (c[..., 1] > 135) & (c[..., 1] < 180) & (c[..., 2] > 85) & (c[..., 2] < 130) & (c[..., 0] > 30)


def box_mean(mask, box):
    h, w = mask.shape
    x0, y0, x1, y1 = (box * [w, h, w, h]).astype(int)
    return float(mask[y0:y1 + 1, x0:x1 + 1].mean())


class HandDetector:
    def __init__(self, batch=4):
        self.dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.net = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).to(self.dev).eval()
        self.batch = batch

    @torch.inference_mode()
    def boxes(self, images):
        """Per RGB image: rows of [score, skin share, x0, y0, x1, y1], coordinates as fractions."""
        out = []
        for i in range(0, len(images), self.batch):
            part = images[i:i + self.batch]
            x = self.proc(images=part, text=["hand."] * len(part), return_tensors="pt",
                          size={"shortest_edge": 288, "longest_edge": 512}).to(self.dev)
            y = self.net(**x)
            score = y.logits.sigmoid()[..., 1].float().cpu().numpy()  # token 1 is "hand"
            box = y.pred_boxes.float().cpu().numpy()
            for img, s, b in zip(part, score, box):
                b = b[s > 0.2]
                xy = np.clip(np.c_[b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 0, 1)
                skin = skin_mask(img)
                share = [box_mean(skin, r) for r in xy]
                out.append(np.c_[s[s > 0.2], share, xy].reshape(-1, 6))
        return out


def sample_frames(path, fps, rate=FPS):
    """(times, RGB frames) at about `rate` per second."""
    cap, step, k, t, f = cv2.VideoCapture(str(path)), max(1, round(fps / rate)), 0, [], []
    while cap.grab():
        if k % step == 0:
            f.append(cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB))
            t.append(k / fps)
        k += 1
    cap.release()
    return np.array(t), f
