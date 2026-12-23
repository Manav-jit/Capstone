# Protocol: six-class segmenter (pre-registered)

Written before any real training run, so the result cannot be read backwards. If the
numbers miss the bars below, the honest answer is to keep the current rules-based fuel map
and say so in the report.

## What it is for

The three-class segmenter in the app knows background, road and building. The scene
contract needs five fuel classes, and the bare-earth step needs to know what is canopy. The
rules in `scene_contract.guess_fuel` fill the gap from height and colour, which is honest
but weak on crop versus bare and on water. This trains the same SegFormer-B0 architecture
on GAMUS's own six classes, so the fuel map comes from a model instead of a rule.

## Data

GAMUS on Hugging Face, `earthflow/GAMUS`. Labels are `classes/<split>/<tile>_CLS.h5`,
values 1 ground, 2 low vegetation, 3 building, 4 water, 5 road, 6 tree, 0 unlabelled.

| split | contents | use |
|---|---|---|
| train | 1,000 DC tiles | training only |
| val | 359 DC + 500 PHL tiles | **PHL only**, so the check is a different city |
| test | 361 DC + 639 NYC tiles | NYC only, read once at the end |

Training on DC and validating on Philadelphia is deliberate: the app's own notes record that
GAMUS train/test geographic separation is unknown, so a same-city split would flatter the
model.

## Metric and bars

Per-class IoU on PHL validation, after bilinear upsampling of the logits to full tile size.
Primary number: mean IoU over building, road, tree and water, because those are the classes
the hazards use.

- **Pass**: mean IoU over those four at least 0.55, with tree IoU at least 0.50.
- **Also required**: building and road IoU must not fall below the current model's
  agreement with GAMUS labels, 0.744 and 0.630 on DC (recorded in the SIH26 notes). Trading
  a worse building mask for a tree class is not a win.
- **Fail**: anything below, after the budget below. Then the rules stay, and the report says
  the fuel map is a rule and why.

## Budget

One GPU session, 45 minutes. On a T4 that is roughly 5,000 steps at 512 px, batch 4, AdamW
6e-4, cosine decay, 10% warmup. Measured reference point: this repository's CPU smoke run
did 0.37 s/step at 192 px, batch 2, on a single core, which is enough to know the loop and
the metric work but nowhere near enough to train.

## Exact commands

```bash
# on the machine with the GPU (Colab T4 or the 6 GB card)
python training/train_segmenter.py --data /path/to/gamus6 --epochs 8 --crop 512 --batch 4 \
    --steps-per-epoch 600 --lr 6e-4 --out seg6.pt
```

The script writes `seg6_report.json` next to the weights with the per-tile IoU. Then:

```bash
cp seg6.pt backend/aether_seg6_b0.pt
AETHER_SEG_WEIGHTS=aether_seg6_b0.pt python3 backend/make_scene.py --image tile.png --mpp 0.33 --out scene
```

## What this does not settle

- GAMUS is American. A tree class learned on Washington and Philadelphia will not know a
  Punjab crop field from a Punjab orchard, and Indian scenes are unlabelled.
- Class imbalance: tree is 45% of a DC tile, water often 0%. Water IoU will be noisy and
  should be read per tile, not pooled.
- The label is a single annotator's call on 0.33 m imagery. A model that matches it has
  matched the labels, not the world.
