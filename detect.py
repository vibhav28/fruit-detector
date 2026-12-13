"""
One-shot, training-free object finder (classical computer vision only).

Scenario: a new product arrives tomorrow with no labelled data. An operator
draws ONE box around one instance of each product. From that one example:

    1. BACKGROUND  learn what "not a product" looks like from the image border
                   (on a line: the belt; here: the cloth). Pixels whose colour
                   differs clearly from it are foreground.
    2. DESCRIBE    each exemplar as a colour histogram (hue 36 x sat 4 x value 4
                   bins) of the foreground pixels inside the ellipse inscribed
                   in the operator's box (corners often hold a neighbour).
    3. SEARCH      every foreground pixel asks "which exemplar explains my colour
                   best?" (histogram back-projection, Bayes with equal priors).
                   The answer is smoothed spatially, giving one mask per label.
    4. SPLIT       touching objects of the same label are separated by shape:
                   distance-transform peaks give one seed (centre + radius) per
                   body; each pixel joins the body it is most inside
                   (additively weighted Voronoi). The exemplar's size sets how
                   far apart two seeds must be. A blob that is still bigger
                   than one exemplar AND clearly non-convex is a clump of
                   pressed-together objects; it is cut in two (k-means on pixel
                   positions) until every piece is convex.
    5. DECIDE      every resulting region is described again (colour + texture
                   histogram of its own pixels) and accepted only if
                     - it matches its label's exemplar (Bhattacharyya >= MIN_SCORE)
                     - it matches that exemplar clearly better than any other
                       label's exemplar (MARGIN)
                     - its area is plausible relative to the exemplar.
    6. TIDY        unclaimed foreground next to an accepted object (a yellow
                   apple flank that looked orange pixel-by-pixel) joins it, so
                   outlines and boxes cover the whole object.

No learned weights and no neural network: numpy + OpenCV core only, all
operations linear in the number of pixels. About 90-110 ms per image at 640 px
on a laptop CPU, a few MB of memory.

Usage:
    python detect.py images/spread_out.jpg                       # boxes from exemplars.json
    python detect.py my_photo.jpg --select --labels apple,orange # draw exemplars by mouse
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Parameters (the same values are used for every image)
# ----------------------------------------------------------------------------
WORK_SIZE = 640             # long side used for processing; boxes are scaled back
HB, SB, VB = 36, 4, 4       # colour histogram: 5 degree hue bins, 4 sat, 4 value
TB = 3                      # texture bins for region descriptors
TEX_EDGES = (1.6, 3.0)      # std-dev of Lab a* over 7x7 px separating the bins
BORDER = 0.04               # fraction of the image edge used to learn background
FG_CHROMA = 18.0            # Lab chroma distance from background = foreground
MIN_SCORE = 0.45            # region vs own exemplar, Bhattacharyya coefficient
MARGIN = 0.10               # ... and must beat every other label by this much
MIN_AREA, MAX_AREA = 0.25, 3.0   # region area / exemplar area
CLUMP_SOLIDITY = 0.88       # a single object is convex; a clump has dents
CLUMP_MIN_AREA = 0.8        # ... and is bigger than one exemplar
COLOURS = [(40, 40, 230), (0, 140, 255), (230, 120, 30), (60, 200, 60), (200, 60, 200)]


# ----------------------------------------------------------------------------
# 1. Background
# ----------------------------------------------------------------------------
def foreground_mask(lab):
    """The background colour is the median of a thin strip around the image
    border. Foreground = pixels whose chroma (a*, b*) is far from it. Using only
    chroma makes cast shadows and creases in the cloth (darker, same colour)
    count as background."""
    h, w = lab.shape[:2]
    b = max(2, int(BORDER * min(h, w)))
    strip = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                            lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(strip, 0)
    d = np.sqrt((lab[..., 1] - bg[1]) ** 2 + (lab[..., 2] - bg[2]) ** 2)
    fg = (d > FG_CHROMA).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    return fill_holes(fg)


def fill_holes(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnts, -1, 255, -1)
    return out


# ----------------------------------------------------------------------------
# 2. Describe
# ----------------------------------------------------------------------------
def colour_bins(hsv):
    h = (hsv[..., 0].astype(np.int32) * HB) // 180
    s = (hsv[..., 1].astype(np.int32) * SB) // 256
    v = (hsv[..., 2].astype(np.int32) * VB) // 256
    return (h * SB + s) * VB + v


def texture_code(bgr):
    """Local chroma variation: std-dev of Lab a* (red-green) in 7x7 px.
    Streaky apple skin is high, uniform orange peel is low. Computed on
    chroma, so shading and highlights barely move it."""
    a = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 1].astype(np.float32)
    m = cv2.blur(a, (7, 7))
    sd = np.sqrt(np.maximum(cv2.blur(a * a, (7, 7)) - m * m, 0))
    return np.digitize(sd, TEX_EDGES).astype(np.int32)


def hist(bins, mask, n):
    h = np.bincount(bins[mask > 0], minlength=n).astype(np.float32)
    # small smoothing along hue so a slight lighting shift does not matter
    h = h.reshape(HB, -1)
    h = 0.5 * h + 0.25 * np.roll(h, 1, 0) + 0.25 * np.roll(h, -1, 0)
    h = h.ravel()
    return h / (h.sum() + 1e-9)


def bhattacharyya(p, q):
    return float(np.sum(np.sqrt(p * q)))


# ----------------------------------------------------------------------------
# 3. Search: per-pixel label from the exemplars
# ----------------------------------------------------------------------------
def label_pixels(cbins, fg, models, radius):
    """P(label | colour) by back-projecting every exemplar's colour histogram
    (equal priors), smoothed over a neighbourhood ~ 1/4 object radius so labels
    form solid blobs. Returns the label index per pixel, -1 = background."""
    H = np.stack([m["chist"] for m in models])          # (labels, bins)
    lik = H[:, cbins]                                    # (labels, h, w)
    post = lik / (lik.sum(0, keepdims=True) + 1e-9)
    k = int(radius / 2) | 1
    post = np.stack([cv2.GaussianBlur(p.astype(np.float32), (k, k), 0) for p in post])
    lab = post.argmax(0)
    lab[fg == 0] = -1
    return lab, post


# ----------------------------------------------------------------------------
# 4. Split touching instances
# ----------------------------------------------------------------------------
def split_instances(mask, radius):
    """Split acre, i.e. the body it is most "inside". For touching round
    objects this cuts along the neck between them and respects their sizes;
    unlike a gradient watershed it is not fooled by streaks or highlights."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(radius * 0.25) | 1,) * 2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = fill_holes(mask)
    if not mask.any():
        return []
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist_s = cv2.GaussianBlur(dist, (0, 0), max(1.0, radius * 0.1))
    ks = int(radius * 0.7) * 2 + 1
    peaks = (dist_s == cv2.dilate(dist_s, np.ones((ks, ks), np.uint8))) & (dist_s > radius * 0.4)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    seeds = [(cx, cy, dist[int(round(cy)), int(round(cx))]) for cx, cy in cents[1:]]
    if not seeds:
        return []
    ys, xs = np.nonzero(mask)
    cost = np.stack([np.hypot(xs - cx, ys - cy) - r for cx, cy, r in seeds])
    owner = cost.argmin(0)
    regions = []
    for i, (cx, cy, _) in enumerate(seeds):
        reg = np.zeros_like(mask)
        reg[ys[owner == i], xs[owner == i]] = 255
        # keep only the connected piece that contains the seed
        _, cc = cv2.connectedComponents(reg)
        keep = cc[int(round(cy)), int(round(cx))]
        if keep:
            regions.append((cc == keep).astype(np.uint8) * 255)
    return regions


def solidity(region):
    cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    return cv2.contourArea(c) / (cv2.contourArea(cv2.convexHull(c)) + 1e-9)


def split_clumps(region, ex_area):
    """Objects pressed together can form one blob with no neck, so they get a
    single seed. Such a blob is both larger than one exemplar and clearly
    non-convex. Cut it in two by k-means on pixel coordinates and repeat until
    every piece is convex or too small to be two objects."""
    area = int((region > 0).sum())
    if area < CLUMP_MIN_AREA * ex_area or solidity(region) >= CLUMP_SOLIDITY:
        return [region]
    ys, xs = np.nonzero(region)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lab, _ = cv2.kmeans(pts, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel()
    parts = []
    for k in (0, 1):
        r = np.zeros_like(region)
        r[ys[lab == k], xs[lab == k]] = 255
        parts.append(r)
    if min((p > 0).sum() for p in parts) < MIN_AREA * ex_area:
        return [region]
    return [q for p in parts for q in split_clumps(p, ex_area)]


def absorb_leftovers(kept, fg, radius, scale):
    """Foreground pixels that ended up in no accepted object (e.g. the yellow
    flank of an apple that looked orange pixel-by-pixel, then was too small to
    be an orange) join the nearest accepted object if it is within half an
    object radius. Outlines and boxes then cover the whole object."""
    if not kept:
        return
    claimed = np.zeros_like(fg)
    for d in kept:
        claimed |= d["_mask"]
    left = (fg > 0) & (claimed == 0)
    if not left.any():
        return
    dists = np.stack([cv2.distanceTransform(255 - d["_mask"], cv2.DIST_L2, 5) for d in kept])
    near = dists.argmin(0)
    ok = left & (dists.min(0) < radius * 0.5)
    for i, d in enumerate(kept):
        add = ok & (near == i)
        m = d["_mask"].copy()
        m[add] = 255
        # keep the main connected body only
        n, cc, st, _ = cv2.connectedComponentsWithStats(m)
        if n > 2:
            m = (cc == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
        d["_mask"] = m
        x, y, w, h = cv2.boundingRect(m)
        d["box"] = [int(round(v / scale)) for v in (x, y, w, h)]


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def detect(bgr, exemplars):
    scale = WORK_SIZE / max(bgr.shape[:2])
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    fg = foreground_mask(lab)
    cbins = colour_bins(hsv)
    rbins = cbins * TB + texture_code(small)              # colour + texture
    NC, NR = HB * SB * VB, HB * SB * VB * TB

    boxes = [(name, b) for name, v in exemplars.items()
             for b in (v if isinstance(v[0], list) else [v])]
    models = []
    for name, (x, y, w, h) in boxes:
        x, y, w, h = [int(round(v * scale)) for v in (x, y, w, h)]
        # use the ellipse inscribed in the operator's box: for round-ish products
        # it excludes the corners, where neighbouring objects or background sit
        m = np.zeros_like(fg)
        cv2.ellipse(m, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, 255, -1)
        m &= fg                                           # only the object's pixels
        models.append({"name": name, "chist": hist(cbins, m, NC), "rhist": hist(rbins, m, NR),
                       "area": max(1, int((m > 0).sum())), "radius": (w + h) / 4,
                       "box": (x, y, w, h)})
    names = list(dict.fromkeys(m["name"] for m in models))

    min_r = min(m["radius"] for m in models)
    pix, post = label_pixels(cbins, fg, models, min_r)

    dets = []
    for name in names:
        idx = [i for i, m in enumerate(models) if m["name"] == name]
        own = [models[i] for i in idx]
        others = [m for m in models if m["name"] != name]
        cmask = np.isin(pix, idx).astype(np.uint8) * 255
        radius = float(np.mean([m["radius"] for m in own]))
        ex_area = float(np.mean([m["area"] for m in own]))
        pieces = [q for r in split_instances(cmask, radius) for q in split_clumps(r, ex_area)]
        for region in pieces:
            area = int((region > 0).sum())
            rh = hist(rbins, region, NR)
            best = max(own, key=lambda m: bhattacharyya(rh, m["rhist"]))
            score = bhattacharyya(rh, best["rhist"])
            rival = max((bhattacharyya(rh, m["rhist"]) for m in others), default=0.0)
            ratio = area / best["area"]
            ok = score >= MIN_SCORE and score - rival >= MARGIN and MIN_AREA <= ratio <= MAX_AREA
            x, y, w, h = cv2.boundingRect(region)
            dets.append({"label": name, "score": round(score, 3), "rival": round(rival, 3),
                         "area_ratio": round(ratio, 2), "accepted": bool(ok),
                         "box": [int(round(v / scale)) for v in (x, y, w, h)],
                         "_mask": region})
    kept = [d for d in dets if d["accepted"]]
    absorb_leftovers(kept, fg, min_r, scale)
    dbg = {"small": small, "fg": fg, "pix": pix, "models": models, "names": names,
           "all": dets, "scale": scale}
    return [{k: v for k, v in d.items() if not k.startswith("_")} for d in kept], dbg


# ----------------------------------------------------------------------------
# Visualisation
# ----------------------------------------------------------------------------
def draw(bgr, dets, names, dbg):
    out = bgr.copy()
    t = max(2, max(bgr.shape[:2]) // 400)
    fs = max(bgr.shape[:2]) / 1500
    # outline each accepted region, then its box and label
    inv = 1 / dbg["scale"]
    accepted = [d for d in dbg["all"] if d["accepted"]]
    accepted.sort(key=lambda d: (names.index(d["label"]), d["box"][1], d["box"][0]))
    counts = {}
    for d in accepted:
        col = COLOURS[names.index(d["label"]) % len(COLOURS)]
        cnts, _ = cv2.findContours(d["_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [(c * inv).astype(np.int32) for c in cnts]
        cv2.drawContours(out, cnts, -1, col, t)
    for d in accepted:
        counts[d["label"]] = counts.get(d["label"], 0) + 1
        col = COLOURS[names.index(d["label"]) % len(COLOURS)]
        x, y, w, h = d["box"]
        cv2.rectangle(out, (x, y), (x + w, y + h), col, max(1, t // 2))
        txt = f'{d["label"]} {counts[d["label"]]} ({d["score"]:.2f})'
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        ty = max(y, th + 8)
        cv2.rectangle(out, (x, ty - th - 8), (x + tw + 8, ty), col, -1)
        cv2.putText(out, txt, (x + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
    summary = "   ".join(f"{n}s: {counts.get(n, 0)}" for n in names)
    (tw, th), _ = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, fs * 1.3, 3)
    cv2.rectangle(out, (0, out.shape[0] - th - 24), (tw + 24, out.shape[0]), (0, 0, 0), -1)
    cv2.putText(out, summary, (12, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.3,
                (255, 255, 255), 3)
    return out


def debug_panel(dbg):
    """exemplars | foreground | per-pixel labels | regions (green = kept, grey = rejected)"""
    small, names = dbg["small"], dbg["names"]
    ex = small.copy()
    for m in dbg["models"]:
        col = COLOURS[names.index(m["name"])]
        x, y, w, h = m["box"]
        cv2.rectangle(ex, (x, y), (x + w, y + h), col, 2)
        cv2.putText(ex, f"exemplar: {m['name']}", (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, col, 2)
    fg = cv2.cvtColor(dbg["fg"], cv2.COLOR_GRAY2BGR)
    pix = np.zeros_like(small)
    for i, m in enumerate(dbg["models"]):
        pix[dbg["pix"] == i] = COLOURS[names.index(m["name"])]
    reg = (small * 0.35).astype(np.uint8)
    for d in dbg["all"]:
        col = (80, 220, 80) if d["accepted"] else (150, 150, 150)
        cnts, _ = cv2.findContours(d["_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(reg, cnts, -1, col, 2)
        x, y, _, _ = cv2.boundingRect(d["_mask"])
        cv2.putText(reg, f'{d["label"][0]} {d["score"]:.2f}/{d["rival"]:.2f}', (x + 3, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    tiles = [ex, fg, pix, reg]
    for t, title in zip(tiles, ["1 exemplars", "2 foreground", "3 pixel labels",
                                "4 regions score/rival"]):
        cv2.putText(t, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3)
        cv2.putText(t, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return np.hstack(tiles) if small.shape[0] > small.shape[1] else \
        np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--exemplars", default=str(Path(__file__).with_name("exemplars.json")),
                    help="JSON: {image_file_name: {label: [x, y, w, h]}}")
    ap.add_argument("--select", action="store_true", help="draw one exemplar box per label with the mouse")
    ap.add_argument("--labels", default="apple,orange")
    ap.add_argument("--out", default=str(Path(__file__).with_name("outputs")))
    args = ap.parse_args()

    img_path = Path(args.image)
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise SystemExit(f"cannot read {img_path}")

    if args.select:
        exemplars = {}
        for lab in args.labels.split(","):
            r = cv2.selectROI(f"Draw a box around ONE {lab}, then press ENTER", bgr, showCrosshair=False)
            exemplars[lab] = [int(v) for v in r]
        cv2.destroyAllWindows()
        print("exemplars:", json.dumps(exemplars))
    else:
        exemplars = json.loads(Path(args.exemplars).read_text())[img_path.name]

    t0 = time.perf_counter()
    dets, dbg = detect(bgr, exemplars)
    ms = (time.perf_counter() - t0) * 1000

    names = dbg["names"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{img_path.stem}_detections.jpg"), draw(bgr, dets, names, dbg))
    cv2.imwrite(str(out_dir / f"{img_path.stem}_debug.jpg"), debug_panel(dbg))
    (out_dir / f"{img_path.stem}_detections.json").write_text(json.dumps(dets, indent=2))

    counts = {n: sum(d["label"] == n for d in dets) for n in names}
    print(f"{img_path.name}: {counts}   [{ms:.0f} ms, {WORK_SIZE}px]")
    for d in dbg["all"]:
        print("   ", "KEEP" if d["accepted"] else "drop",
              {k: v for k, v in d.items() if not k.startswith("_") and k != "accepted"})


if __name__ == "__main__":
    main()
