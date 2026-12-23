# Egocentric video QC: write-up

The checker measures each clip with simple picture signals, looks for hands with an object detector, and asks a
vision-language model whether each label matches the frames. On the 80 evaluation clips it passes 30, fails 30 and
sends 20 to review, with 15 label flags.

**It catches video problems well and wrong labels only partly.** On the development clips the total cost is 13 and no
bad clip passes, but I designed the rules on those clips. When I planted 33 new mistakes in good labels, it flagged
only 13. I trust the second number more.

## Results on the 40 development clips

| | Cost (lower is better) | Verdicts right |
|---|---|---|
| Full checker | **13** | 33 of 40 |
| Video checks only | 51 | 30 of 40 |
| Fail everything | 44 | 15 of 40 |
| Pass everything | 180 | 19 of 40 |

Label review found 5 of the 6 clips with wrong labels, naming the right kind each time, with 2 flags the key does not
list (precision 0.71, F1 0.77).

I recomputed the development label results with the final code, and these scores did not change. A cold start on four
clips also reproduced their outputs; I have not rerun all 120 from nothing.

**Planted mistakes, a fairer test** (`tools/planted_labels.py`): one random mistake at a time in clips whose labels are
right. I ran it after fixing the rules and changed nothing afterwards.

| Mistake | Planted | Found | Right kind | Corrected |
|---|---|---|---|---|
| Wrong verb | 10 | 6 | 6 | 3 |
| Wrong noun | 11 | 5 | 3 | 3 |
| Invented action | 4 | 2 | 1 | 1 |
| Wrong timing | 8 | 0 | 0 | 0 |
| **All** | **33** | **13** | **10** | **7** |

Three more were left unflagged but doubted, which sends a clip to review. The test uses development clips I had already
seen, and random mistakes may be easier or harder than real ones.

## 1. Design choices

| Problem | What the checker looks at | Why |
|---|---|---|
| Broken file | Frames that decode against `metadata.csv`, rotation flag, gaps between timestamps | Exact facts; no picture needed |
| Frozen frames | Longest run of near-identical frames | Copies differ by almost nothing, and no unfrozen development clip held that still for 8 frames |
| Dropped frames | A frame change over 3 times larger than any nearby, worth at least 9 frames of normal motion | The second condition spares quick movements in good clips |
| Motion blur | How much detail a second blur removes (Crete et al.), total smeared time, and smear that camera motion does not explain | Fast head turns smear briefly in good clips. Smear without motion is a fault |
| Dark | Brightness, absolute and against the clip's own median | Only ever leads to review, as the README says |
| Hands | Grounding DINO boxes for "hand", 1.5 times a second, discounted when the box has little skin colour | The detector alone also fired on a backpack |
| No task, sparse activity | No labels at all, or labels covering under 35% of the clip | Cheap. The hand check supports it |
| Wrong labels | Two looks by Qwen3-VL 4B, below | |

**Label review.** The first look asks, for each label, "is the person doing this?" on six frames. Labels under 10% go to
a second look: the same question on eight frames, about 40 other nouns, the common verbs, and the same label shifted
earlier and later. A label is flagged only if both looks all but rule it out **and** something explains the mistake:
another verb, noun or time fits, or nothing named in the label is there. If at least 70% of a clip's labels are
rejected, they belong to another clip.

One guard matters: when a doubted noun appears in several labels of the same clip (`juicer`, `salami`), the label
stands. The model not knowing a word is likelier than the annotator being wrong every time.

**Verdicts.** Any fail reason or label flag fails the clip. Clips with an unexplained doubt about a label go to review
while the budget of 20 lasts; beyond it, the least doubtful would go back to pass. Here 15 video and 5 label reviews
fit exactly.

**Tuning without overfitting.** README limits are used directly where they exist. For the hand threshold, 0.36 to 0.42
gives the same development cost. I use 0.36, the low end: 0.33 already passes a bad clip. For cuts, where development
has two examples, I removed 6 or 20 frames from good clips to compare settings. I looked at frames from some evaluation
clips while debugging the video checks. No verdict or flag was set by hand.

## 2. Alternatives I rejected

- **Flagging every label the model doubts.** 17% of good labels score under 10%, about 100 false flags on evaluation.
- **Flagging missing actions.** Unlabelled stretches in good clips looked as busy to the model as the one real missing
  action. The checker never reports this kind.
- **Blur score alone.** It rates several usable clips as badly as real smears.
- **MediaPipe hands.** It would not run in my existing environment, so I moved to an open-vocabulary detector without
  comparing accuracy.
- **A larger model through an API.** Allowed, and probably better at labels. I ran everything locally to keep the
  clips on one machine at no cost; it is the first thing I would try next.

## 3. Failure cases

1. **Labels that are late or early (0 of 8 planted found).** Kitchen actions repeat and overlap, so a label moved by
   2 s often still looks right: one scored 0.996. The flag also needs the true time to be free of other labels, which is
   rare in busy clips. The one development case (`c_40c6`) worked because it left a gap. A fix would find when each
   action starts and ends, instead of asking yes or no about a window.
2. **`c_bca5`, a good clip the checker fails.** It flags `pull bin` (19.4-24.0 s) as invented. The frames show hands
   working dough in a bowl and no bin, so this may be an error in the source data, but the key passes the clip and I
   count it as wrong. `c_8f82` is the mirror image: it fails correctly, but only thanks to a flag the key does not list
   (`insert oil`). The hand check alone saw 6 s without hands, not 12, and would have said review.
3. **`c_327e`, dark and smeared, sent to review instead of fail.** Each problem alone is borderline by my rules. The
   reviewer failed it because together they hide the action. One example was too little to set a combined rule.

Corrections are weaker than detection: in `c_59ca` the checker rightly rejects `wash glass`, then suggests `sponge`
where the reviewer says cloth. I expect some of the 30 passed evaluation clips to hide a wrong label, at 10 points each.

## Bonus: outlines

Outlines are checked by how they move: hands that swap places, an outline that jumps away and back by the same amount, a
hand that vanishes while the detector still sees it, or all outlines jumping when the picture does not. This caught 4 of
the 5 development examples (one flagged 20 frames too early) with 1 false alarm. On planted errors it found every swap,
55% of shifts, 33% of missing hands and 29% of out-of-step outlines. Wrong names are not checked. It made 9 flags on
evaluation. Only `egoqc/outlines.py` reads `polygons/`.

## Speed, and 10,000 hours

120 clips (43 minutes of video) take about 4 hours on an 8 GB M3, over 3 of them in the label model. That is over
5 times slower than real time, so 10,000 hours would need a different setup:

- Run file, freeze, cut, blur and darkness checks on everything first, on CPUs. Clips that fail need no model.
- Run hands and labels on batched GPUs, on the clips that are left.
- Have people audit a random sample of **passed** clips. That is the only way to see what the checker misses.
- Feed reviewer decisions back to set thresholds per camera and site, and watch the fail rate of each for drift.

## Tools used

- **Models:** Qwen3-VL-4B-Instruct (4-bit MLX build), Grounding DINO tiny. I trained nothing, and did not look up the
  original EPIC-KITCHENS or VISOR annotations.
- **Libraries:** OpenCV, NumPy, PyTorch, Transformers, MLX and mlx-vlm, Pillow, ffmpeg.
- **AI assistant:** Claude Code (Claude Opus) wrote the code, ran the experiments and drafted this write-up under my
  direction. It is a cloud service and saw still frames and labels while debugging. No paid model API is part of the
  checker.
