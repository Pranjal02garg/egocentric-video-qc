# Egocentric video QC

Checks first-person kitchen clips and their action labels, and gives each clip a verdict: pass, review or fail.
[WRITEUP.md](WRITEUP.md) explains the design, results and failures.

## Run it

Needs [uv](https://docs.astral.sh/uv/), ffmpeg (for `ffprobe`) and an Apple Silicon Mac: the label model runs on MLX.
About 3.8 GB of model weights download from Hugging Face on the first run.

```bash
uv sync && uv run python run.py --data path/to/egoqc_takehome_v1
```

From nothing, all 120 clips take about 4 hours on an 8 GB M3, nearly all of it in the label model. Results per clip
are kept in `cache/`, so an interrupted run continues, and a repeat run takes seconds. Delete `cache/` to recompute.

To try a few clips: add `--clips c_8dae c_1dca`.

## Outputs

| File | What |
|---|---|
| `outputs/predictions.csv` | Verdict for each of the 80 evaluation clips |
| `outputs/label_flags.csv` | Wrong labels found, with corrections |
| `outputs/polygon_flags.csv` | Bonus: wrong outlines |
| `outputs/dev_*.csv`, `outputs/dev_report.json` | The same for the development clips, and their scores |

## Code

| File | What |
|---|---|
| `run.py` | Runs the stages in order and writes the outputs |
| `egoqc/signals.py` | Blur, brightness, motion, cuts and file facts, per frame |
| `egoqc/hands.py` | Hand detection |
| `egoqc/checks.py` | Video rules: signals to problems |
| `egoqc/vlm.py`, `egoqc/labels.py` | Yes/no questions to the vision-language model about each label |
| `egoqc/decide.py` | Label flags, verdicts and the review budget |
| `egoqc/outlines.py` | Bonus. The only code that reads `polygons/` |
| `egoqc/score.py` | The brief's scoring |
| `tools/planted_labels.py` | Plants wrong labels in good clips to measure what label review misses |
