# Egocentric video QC: write-up

My checker does three things for each clip. It measures the video (blur, brightness, motion, timing), looks for hands
with an object detector, and asks a vision-language model whether each label matches the frames. On the 80 evaluation
clips it gives 30 pass, 30 fail and 20 review, with 15 label flags.

It is good at video problems and only partly good at wrong labels. On the development clips the cost is 13 and no bad
clip passes, but I built the rules on those same clips. When I planted 33 new label mistakes, it flagged only 13. I
trust that second number more.

## Results on the 40 development clips

| | Cost (lower is better) | Verdicts right |
|---|---|---|
| Full checker | **13** | 33 of 40 |
| Video checks only | 51 | 30 of 40 |
| Fail everything | 44 | 15 of 40 |
| Pass everything | 180 | 19 of 40 |

It found 5 of the 6 clips with wrong labels and named the right kind of mistake each time. It also raised 2 flags that
are not in the key (precision 0.71, F1 0.77).

I ran the development label checks again with the final code and got the same scores. Four clips run from an empty cache
also gave the same outputs. I have not rerun all 120 clips from nothing.

**Planted mistakes** (`tools/planted_labels.py`). I took clips with correct labels and added one random mistake at a
time. I did this after the rules were fixed and changed nothing afterwards.

| Mistake | Planted | Found | Right kind | Corrected |
|---|---|---|---|---|
| Wrong verb | 10 | 6 | 6 | 3 |
| Wrong noun | 11 | 5 | 3 | 3 |
| Invented action | 4 | 2 | 1 | 1 |
| Wrong timing | 8 | 0 | 0 | 0 |
| **All** | **33** | **13** | **10** | **7** |

Three more were not flagged but were doubted, which sends a clip to review. This test has limits: I had already seen
these clips, and random mistakes may be easier or harder to spot than real ones.

## 1. Design choices

| Problem | What I check | Why |
|---|---|---|
| Broken file | Frames that decode against `metadata.csv`, rotation flag, gaps between timestamps | These are facts about the file, so no model is needed |
| Frozen frames | Longest run of near-identical frames | No unfrozen development clip stayed that still for 8 frames |
| Dropped frames | A frame change over 3 times larger than any nearby, and worth at least 9 frames of normal motion | The second condition avoids flagging quick movements |
| Motion blur | How much detail a second blur removes (Crete et al.), total smeared time, and smear that camera motion does not explain | Good clips smear briefly when the head turns. Smear without motion is a fault |
| Dark | Brightness, on its own and against the clip's median | Only leads to review, as the README says |
| Hands | Grounding DINO boxes for "hand", 1.5 times a second, scored lower when the box has little skin colour | Without the colour check it also fired on a backpack |
| No task, sparse activity | No labels, or labels covering under 35% of the clip | Cheap, and the hand check supports it |
| Wrong labels | Two looks by Qwen3-VL 4B | Explained below |

**Label review.** First I show the model six frames per label and ask "is the person doing this?". Labels that score
under 10% get a second look: the same question on eight frames, then about 40 other nouns, the common verbs, and the
same label moved earlier and later. I flag a label only if both looks almost rule it out **and** there is an explanation:
another verb, noun or time fits, or nothing named in the label is there. If at least 70% of a clip's labels are
rejected, I treat them as labels from another clip.

If a doubted noun appears in several labels of the same clip (`juicer`, `salami`), I keep the label. It is more likely
that the model does not know the word than that the annotator was wrong every time.

**Verdicts.** Any fail reason or label flag fails the clip. If a label is doubted but I cannot explain why, the clip goes
to review, as long as the budget of 20 allows. After that, the least doubtful clips would go back to pass. Here 15 video
reviews and 5 label reviews use the budget exactly.

**Avoiding overfitting.** Where the README gives a limit, I use it. For the hand threshold, anything from 0.36 to 0.42
gives the same development cost. I use 0.36, but the margin is thin: 0.33 already passes a bad clip. Development has only
two clips with cuts, so I removed 6 or 20 frames from good clips to compare settings. Frames from some evaluation clips
were looked at while debugging the video checks, but no verdict or flag was set by hand.

## 2. Alternatives I rejected

- **Flagging every label the model doubts.** 17% of correct labels score under 10%. That would be about 100 false flags
  on the evaluation clips.
- **Flagging missing actions.** To the model, unlabelled parts of good clips looked as busy as the one real missing
  action. The checker never reports this kind of mistake.
- **Blur score alone.** It scores several usable clips as badly as real smears.
- **MediaPipe hands.** It did not run in my existing environment, so I used an open-vocabulary detector. I did not
  compare their accuracy.
- **A larger model through an API.** It is allowed and would probably judge labels better. I kept the checker local so
  it costs nothing and sends no clips out. This is the first thing I would try next.

## 3. Failure cases

1. **Labels that are early or late: 0 of 8 found.** Kitchen actions repeat and overlap, so a label moved by 2 s often
   still looks right. One of them scored 0.996. My rule also needs the true time to be free of other labels, which is
   rare in busy clips. The development case (`c_40c6`) worked because it left a gap. A better method would find when each
   action starts and ends.
2. **`c_bca5`: a good clip that I fail.** The checker says `pull bin` (19.4-24.0 s) is invented. The frames show hands
   working dough in a bowl and no bin, so the source label may be wrong, but the key passes the clip and I count it as my
   error. `c_8f82` is the opposite. It fails correctly, but only because of a flag that is not in the key (`insert oil`).
   The hand check saw 6 s without hands instead of 12 and would have said review.
3. **`c_327e`: dark and smeared, sent to review instead of fail.** Each problem is borderline by my rules, but the
   reviewer failed it because together they hide the action. I did not want to add a combined rule from one example.

Corrections are weaker than detection. In `c_59ca` the checker is right to reject `wash glass`, but suggests `sponge`
where the reviewer says cloth. I also expect some of the 30 passed evaluation clips to have a wrong label I missed, and
each of those costs 10 points.

## Bonus: outlines

I check how outlines move over time: hands that swap places, an outline that jumps away and back, a hand outline that
disappears while the detector still sees the hand, or all outlines jumping when the picture does not. This found 4 of the
5 development examples (one flagged 20 frames too early) with 1 false alarm. On planted errors it found all swaps, 55% of
shifts, 33% of missing hands and 29% of out-of-step outlines. I do not check for wrong object names. It made 9 flags on
the evaluation clips. Only `egoqc/outlines.py` reads `polygons/`, so outlines never affect verdicts or label flags.

## Speed, and 10,000 hours

120 clips (43 minutes of video) take about 4 hours on an 8 GB M3, and over 3 of those are the label model. That is more
than 5 times slower than real time. For 10,000 hours I would:

- Run the file, freeze, cut, blur and darkness checks first, on CPUs. Clips that fail there need no model.
- Run hands and labels in batches on GPUs for the remaining clips.
- Have people check a random sample of **passed** clips, because that is the only way to see what the checker misses.
- Use reviewer decisions to set thresholds per camera and site, and watch each one's fail rate for drift.

## Tools used

- **Models:** Qwen3-VL-4B-Instruct (4-bit MLX build) and Grounding DINO tiny. I trained nothing, and did not look up the
  original EPIC-KITCHENS or VISOR annotations.
- **Libraries:** OpenCV, NumPy, PyTorch, Transformers, MLX, mlx-vlm, Pillow and ffmpeg.
- **AI assistant:** Claude Code, used for coding, experiments and drafting this write-up. It is a cloud service and saw
  still frames and labels while debugging. The checker itself uses no paid model API.
