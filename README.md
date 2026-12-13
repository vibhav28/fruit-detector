# One-shot fruit finder (classical CV, no detectors)

The task: find and label every apple and orange in a photo. There's no
labelled data, no training, and no pre-trained detector of any kind (no YOLO,
SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT or VLMs). It has to stay
light enough for an edge device.

The approach: an operator draws **one box around one example of each product**.
That single example is the whole "model". Everything else is plain OpenCV and
numpy.

## Images

Three photos I took myself, of 5 apples and 4 oranges, on a white cloth:

| File | Setup | Visible fruit |
|---|---|---|
| `images/spread_out.jpg` | fruit laid out apart from each other | 5 apples, 4 oranges |
| `images/bowl_top.jpg` | fruit piled in a glass bowl, top view | 4 apples, 2 oranges (the rest hidden underneath) |
| `images/bowl_side.jpg` | fruit piled in a glass bowl, angled | 5 apples, 2 oranges |

## How to run

```bash
pip install opencv-python numpy
```

```bash
python detect.py images/spread_out.jpg
```

```bash
python evaluate.py
```

To try a new photo or product, draw one box per label with the mouse:

```bash
python detect.py my_photo.jpg --select --labels apple,orange
```

Outputs go to `outputs/`:
- `*_detections.jpg`: each object's outline, its box, its label, and the counts
- `*_debug.jpg`: the pipeline stages side by side (example boxes, foreground,
  per-pixel labels, and candidate regions with their scores)
- `*_detections.json`: boxes and scores

## Pipeline

1. **Background.** The background colour is learned from a thin strip around
   the image border (on a production line this would be the conveyor belt;
   here it is the cloth). A pixel counts as foreground if its *chroma* (Lab
   a\*, b\*) is far from that colour. Brightness is ignored, so shadows,
   creases and the glass bowl all count as background.

2. **Describe.** Each example is turned into a colour histogram (36 hue × 4
   saturation × 4 brightness bins). Only foreground pixels inside the ellipse
   inscribed in the operator's box are used, because the box corners often
   hold a neighbouring fruit.

3. **Search (pixel level).** Every foreground pixel asks which example explains
   its colour best. This is histogram back-projection with equal priors (Bayes).
   The answers are smoothed spatially, so each fruit comes out as a solid blob,
   giving one mask per label.

4. **Split touching objects.** Peaks of the distance transform give one seed
   (a centre and a radius) per round body. The example's size sets how far
   apart two peaks must be. Each pixel then joins the body it is most "inside",
   measured as distance to the centre minus that seed's radius. This cuts along
   the neck between two touching fruit.

   Fruit pressed together can still form one blob with no neck. A blob that is
   **bigger than about one example and clearly non-convex** (solidity < 0.88)
   is treated as a clump. It is cut in two (k-means on pixel positions) until
   every piece is convex. A single fruit is convex, with solidity of 0.92 or
   more in all three photos.

5. **Decide (what counts as a match).** Each region is described again, this
   time with colour plus a texture channel: local variation of Lab a\*, which
   picks up streaky apple skin versus uniform orange peel. A region is accepted
   only if all of these hold:
   - it is similar enough to its own label's example (Bhattacharyya ≥ 0.45)
   - it beats every other label's example by at least 0.10 (the labels compete,
     so looking a bit like an apple isn't enough; it has to look more like the
     apple than the orange)
   - its area is between 0.25× and 3× the example's

6. **Tidy.** Foreground pixels that no accepted object claimed join the nearest
   object within half a radius. For example, the yellow side of an apple can
   look orange pixel by pixel, then get thrown out as too small to be an orange.
   This puts it back, so outlines and boxes cover the whole fruit.

The same parameters are used for all three photos.

## Results

Scored by `evaluate.py` against my hand-drawn boxes in `ground_truth.json`. A
hit needs the right label and IoU ≥ 0.3.

| Image | Apples | Oranges | False alarms |
|---|---|---|---|
| spread_out | **5 / 5** | **4 / 4** | 0 |
| bowl_top | **4 / 4** | **2 / 2** | 0 |
| bowl_side | 3 / 5 | **2 / 2** | 0 |
| **Total** | | | **precision 1.00, recall 0.91** |

It takes about 90–110 ms per image at 640 px on a laptop CPU, with a few MB of
memory and no model files.

**Misses in bowl_side:**
- The small apple at the back right, which is mostly hidden.
- The yellow-red apple on the left. Most of its skin is yellow, and the example
  apple is dark red, so its pixels split between the two labels and it merges
  into a neighbour.

## What I tried first, and the limits

- **Version 1, per-pixel colour plus watershed,** failed on a warm-lit photo
  where orange peel, yellow apple skin and a wooden bowl were all the same
  colour.
- **Version 2, sliding windows with an integral histogram plus class
  competition,** worked better but gave loose, window-sized boxes and struggled
  with touching fruit.
- **The current version** works because the background is known and distinct,
  which is realistic for a production line with a fixed belt. It gives
  outlines rather than fixed windows.
- **OpenCV's watershed was also tried for the splitting step and dropped.** It
  grows regions along the smallest colour change, so the streaks on apple skin
  stopped the regions short. The weighted nearest-seed rule doesn't have that
  problem.
- **One example covers one look.** A yellow apple next to a dark-red example is
  the main failure. `exemplars.json` accepts a list of boxes per label, so a
  second example per variety can be added.
- **The splitting step assumes roughly round, convex objects.** Bottles or
  cartons would need the clump rule swapped for a box-shaped prior from the
  example.
- **Parameters were chosen while looking at these three photos,** so the
  numbers are optimistic for new scenes.

## Files

- `detect.py`: the detector (single file, numpy + OpenCV only)
- `evaluate.py`: precision and recall against `ground_truth.json`
- `exemplars.json`: the one box per label used for each image
- `ground_truth.json`: hand labels, used only for scoring
- `images/`, `outputs/`
