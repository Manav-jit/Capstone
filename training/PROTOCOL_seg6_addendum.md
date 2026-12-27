# Addendum to PROTOCOL_seg6: what the first run measured, and what run 2 changes

Written 26 Dec 2026, after the first Colab run printed FAIL and **before** its per-class IoU
numbers were in hand, and before the second run was made. The order matters: the defects below
were found by reading the code and the data, not by looking at a result and working backwards.

The original protocol is not edited. Its bar is reported as written. This file adds a second,
separate reading with its own argument, and says up front which is which.

---

## 1. Three defects in the first run, all in the implementation

### 1a. The encoder was never pretrained

`build_model()` was:

```python
cfg = SegformerConfig.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
cfg.num_labels = NUM_CLASSES
model = SegformerForSemanticSegmentation(cfg)
```

`SegformerConfig.from_pretrained` loads the config JSON only. Building the model from that
config gives the right architecture with random weights: the ADE checkpoint is never read.
Measured 26 Dec by building both ways and comparing every shared tensor: **204 of 205 tensors
differed** from the ADE checkpoint (the one match is a constant). So run 1 trained a
SegFormer-B0 from scratch on 400 tiles for 5,000 steps.

The docstring claimed "SegFormer-B0, 512x512 pretrained, re-headed to 6 classes". It was not.
That is the single most likely reason the result is far from the bar, and it costs nothing to
fix: one call to `from_pretrained(..., num_labels=7, ignore_mismatched_sizes=True)`.

### 1b. No learning-rate schedule

The protocol's budget line says "AdamW 6e-4, cosine decay, 10% warmup". The script built a
plain AdamW and never touched the learning rate: constant 6e-4 for all 5,000 steps. With a
randomly initialised head at that rate the pretrained encoder (had there been one) is disturbed
hardest in exactly the first few hundred steps. Fixed with a per-step warmup+cosine lambda.

### 1c. The score counted an absent class as a failure

The scoring cell did `sum(p.get(k, 0.0) for k in keys) / 4` per tile and averaged over tiles.
`miou()` omits a class when it is absent from both prediction and target, so `.get(k, 0.0)`
turns "this tile has no water" into "water IoU 0.0 on this tile".

How often is water absent? Measured 26 Dec:

- DC validation tiles (6 of 6, local): water in **1 of 6**; 0.0% of the tile in the other five.
- PHL validation tiles (first 10 of the 500, downloaded): water in **1 of 10** (1.2% of that
  tile); 0.0% in the other nine.

So on his validation set, water contributes 0.0 to the four-class mean on about nine tiles in
ten, no matter what the model does.

## 2. The arithmetic consequence: the pass bar could not be met as scored

`mean = (building + road + tree + water) / 4 >= 0.55` needs `building + road + tree + water >= 2.20`.

With water at 0 on 90% of tiles, the water term averages at most about 0.05, so
`building + road + tree` must average **about 0.72**. The best building IoU this repository has
recorded on PHL is **0.715** (GAMUS official-test reserve, from a model fine-tuned on PHL
tiles). No model in this project has reached a 0.72 average over building, road and tree on
Philadelphia.

Conclusion: **the four-class mean bar was unreachable on this validation set for any model**,
and a FAIL from it carries almost no information about model quality. The bar was written
assuming water exists in the validation tiles; in GAMUS DC and PHL urban tiles it mostly does
not.

This is a defect in the metric's implementation and in the bar's premise. It is not a licence
to lower the number: both the old number and the pooled number are reported below.

## 3. The floors were taken from the wrong row of the table

The protocol required building IoU >= 0.744 and road >= 0.630, described as "what the current
model agrees with GAMUS labels". Those are the **DC** numbers, from `VALIDATION.md` section 2:

| Set | Road IoU | Building IoU |
| --- | --- | --- |
| DC validation (33 tiles, reused in development) | 0.630 | 0.744 |
| PHL dev (40 tiles) | 0.579 | 0.665 |
| GAMUS official-test reserve, read once: PHL | 0.590 | 0.715 |

Three reasons the DC row is the wrong comparison for a DC-trained model validated on PHL:

1. It is a different city from the one being validated on.
2. That DC set was **reused in development**, and `AETHER_NOTES.md` records the checkpoint was
   chosen on it "by a tie-break that was not written down beforehand". It is not held out.
3. The deployed segmenter was fine-tuned 600 steps on a DC + NYC + PHL mix, so it has seen PHL
   tiles. The new model trains on DC only.

The like-for-like baseline is the **DC-only predecessor weights on PHL**, recorded in
`AETHER_NOTES.md` (22 Nov): road **0.302**, building **0.538**. That is what a DC-trained model
scores on this city today.

So the honest floors for run 2, on PHL, are:

- road >= **0.302** and building >= **0.538**: beat the DC-only predecessor on the same city, or
  the six-class model has bought tree and water with a worse footprint mask, which is not a win.
- for context, not as a bar: the deployed DC+NYC+PHL model scores 0.579 / 0.665 on PHL dev and
  0.590 / 0.715 on the reserve. A DC-only model beating those would be surprising.

## 4. What run 2 changes

Code, all in `training/train_segmenter.py`, all committed before the run:

1. `build_model()` uses `from_pretrained(..., num_labels=7, ignore_mismatched_sizes=True)`.
2. Per-step warmup (10%) then cosine decay to zero.
3. Evaluation slides non-overlapping 512 windows over the **whole** 1024x1024 tile (the protocol
   said "full tile size"; run 1 scored one 512 centre crop, about a quarter of the tile), and
   accumulates a 7x7 confusion matrix over the whole validation set.
4. The reported number is **pooled** per-class IoU: intersection and union summed over every
   validation tile, then averaged over building, road, tree and water. A class absent from a
   tile no longer drags the mean to zero; the count of tiles containing each class is reported
   next to it.
5. `--class-weights inv` exists but stays **off** for run 2, so the run differs from run 1 only
   by the fixes above. If it is used later, it is a separate arm.
6. Numpy is seeded.

Budget: unchanged, 5,000 steps at 512 px, batch 4, one T4 session, about 45 minutes. Full-tile
evaluation adds 400 forward passes over 100 tiles, roughly 3 to 4 minutes.

## 5. Verdict rules, fixed before the run

Reported for run 2, both of them, side by side:

- **Original bar, as written**: pooled four-class mean >= 0.55, tree >= 0.50, building >= 0.744,
  road >= 0.630. Report the old per-tile-with-zeros number too.
- **Corrected reading, argued in sections 2 and 3**: pooled four-class mean >= 0.55 with tree
  >= 0.50, and building >= 0.538, road >= 0.302 (beat the DC-only predecessor on PHL).

Ship the six-class weights only if the corrected reading passes **and** the building/road
numbers are not below the DC-only predecessor. Otherwise the rules-based fuel map stays, and
the report says the fuel map is a rule, with these numbers as the reason.

**Stop rule, so a third run is not automatic**: if pooled four-class mean is below 0.45, or
building is below 0.50, the answer is no. Rules stay, the report records one failed attempt with
its numbers, and that is the end of it.

## 6. What I expect, written down so it can be wrong

With the encoder actually pretrained, on PHL, after 5,000 steps: building 0.55 to 0.70, road
0.35 to 0.55, tree 0.60 to 0.75, water pooled 0.2 to 0.5 (dominated by the tenth of tiles that
have any water). That puts the pooled four-class mean around **0.45 to 0.60: borderline**. It
may still miss. If it does, the rules stay and the protocol was right to insist on a bar.

What this does not settle, unchanged from the original protocol: GAMUS is American, so a tree
class learned on Washington and Philadelphia says nothing about a Punjab orchard; and matching
an annotator's label is not matching the world.
