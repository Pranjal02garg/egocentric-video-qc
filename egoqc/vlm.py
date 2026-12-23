"""Local vision-language model (Qwen3-VL 4B, 4-bit, MLX): P(yes) for many questions about one set of frames."""
import mlx.core as mx
import numpy as np
from mlx_vlm import load
from mlx_vlm.models.cache import make_prompt_cache
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import prepare_inputs
from PIL import Image

MODEL = "mlx-community/Qwen3-VL-4B-Instruct-4bit"


class VLM:
    def __init__(self):
        self.model, self.proc = load(MODEL)
        mx.set_wired_limit(int(4.2e9))  # keep the weights resident on an 8 GB machine
        mx.set_cache_limit(int(3e8))
        self.tok = getattr(self.proc, "tokenizer", self.proc)
        self.yes = [self.tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes")]
        self.no = [self.tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no")]

    def _start(self, frames, intro):
        """Encode frames and shared text once. Returns (cache, text that ends the turn)."""
        prompt = apply_chat_template(self.proc, self.model.config, intro + "@@", num_images=len(frames))
        head, tail = prompt.split("@@")
        x = prepare_inputs(self.proc, images=[Image.fromarray(f) for f in frames], prompts=head)
        cache = make_prompt_cache(self.model.language_model)
        extra = {k: v for k, v in x.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
        self.model(x["input_ids"], x["pixel_values"], mask=None, cache=cache, **extra)
        mx.eval([c.state for c in cache])
        return cache, tail

    def _feed(self, cache, ids):
        return self.model.language_model(mx.array([ids]), cache=cache).logits[0, -1]

    def p_yes(self, frames, intro, questions):
        """P(yes) against P(no) for each question, sharing one encoding of the frames."""
        cache, tail = self._start(frames, intro)
        out = []
        for q in questions:
            ids = self.tok.encode(q + tail, add_special_tokens=False)
            z = self._feed(cache, ids).astype(mx.float32)
            y, n = mx.logsumexp(z[mx.array(self.yes)]), mx.logsumexp(z[mx.array(self.no)])
            out.append(float(mx.sigmoid(y - n)))
            for c in cache:
                c.trim(len(ids))
        return np.array(out)

    def answer(self, frames, text, max_tokens=24):
        """Short greedy answer."""
        cache, tail = self._start(frames, text)
        ids, out = self.tok.encode(tail, add_special_tokens=False), []
        for _ in range(max_tokens):
            t = int(mx.argmax(self._feed(cache, ids)))
            if t in (self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")):
                break
            out.append(t)
            ids = [t]
        return self.tok.decode(out).strip()
